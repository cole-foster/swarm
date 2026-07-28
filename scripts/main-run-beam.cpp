// Fixed-parameter Beam Search runner for comparison with single-stage Swarm Search.

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <CLI11.hpp>
#include <datasets.hpp>
#include <graphs.hpp>
#include <swarm/beam-search.hpp>

int main(int argc, char** argv) {
  CLI::App app{"Run the non-atomic Beam Search baseline"};

  std::string dataset_name;
  std::string dataset_path;
  std::string queries_path;
  std::string groundtruth_path;
  std::string graph_name;
  std::string graph_path;
  std::string output_path{"beam-profile-summary.csv"};
  size_t k = 10;
  size_t num_queries = 1000;
  size_t warmup_queries = 0;
  size_t num_threads = 1;
  size_t beam_width = 32;
  size_t max_beam_width = 0;
  size_t max_steps = 10000;
  size_t max_neighbors = 0;
  bool profile = false;

  app.add_option("-D,--dataset_name", dataset_name)->required();
  app.add_option("-P,--dataset_path", dataset_path)->required();
  app.add_option("-Q,--queries_path", queries_path)->required();
  app.add_option("--gt_path", groundtruth_path, "Optional ground truth for recall");
  app.add_option("--gn,--graph_name", graph_name)->required();
  app.add_option("-G,--graph_path", graph_path)->required();
  app.add_option("-o,--output", output_path, "Summary CSV output path");
  app.add_option("-k", k);
  app.add_option("-T,--num_queries", num_queries, "0 means all queries");
  app.add_option("--warmup_queries", warmup_queries);
  app.add_option("-n,--num_threads", num_threads,
                 "Independent one-thread queries processed concurrently")->required();
  app.add_option("-b,--beam_width", beam_width)->required();
  app.add_option("--max_beam_width", max_beam_width, "0 uses beam_width");
  app.add_option("--max_steps", max_steps);
  app.add_option("--max_neighbors", max_neighbors, "0 means all neighbors");
  app.add_flag("--profile", profile,
               "Time distance, visited-list, and beam operations");
  CLI11_PARSE(app, argc, argv);

  if (num_threads == 0 || k == 0 || beam_width == 0) {
    throw std::runtime_error("num_threads, k, and beam_width must be positive");
  }

  const auto dataset_kind = datasets::to_DatasetName(dataset_name);
  const auto graph_kind = graphs::to_GraphName(graph_name);
  if (dataset_kind == datasets::DatasetName::NONE) {
    throw std::runtime_error("Unrecognized dataset name: " + dataset_name);
  }
  if (graph_kind == graphs::GraphName::NONE) {
    throw std::runtime_error("Unrecognized graph name: " + graph_name);
  }

  std::cout << "Loading dataset and queries...\n";
  datasets::Dataset<float> loaded_dataset;
  loaded_dataset.load_dataset(dataset_kind, dataset_path);
  loaded_dataset.load_queries(dataset_kind, queries_path);
  if (!groundtruth_path.empty()) {
    loaded_dataset.load_groundtruth(dataset_kind, groundtruth_path);
  }

  std::cout << "Loading graph...\n";
  graphs::Graph loaded_graph;
  loaded_graph.load(graph_path, graph_kind);
  if (loaded_graph.get_dataset_size() != loaded_dataset.get_dataset_size()) {
    throw std::runtime_error("Graph and dataset contain different numbers of points");
  }

  swarm::DistanceType distance_type = swarm::DistanceType::L2;
  if (loaded_dataset.get_distance_type() == datasets::DistanceType::IP) {
    distance_type = swarm::DistanceType::IP;
  }
  swarm::Dataset dataset(loaded_dataset.get_data_ptr(), loaded_dataset.get_dataset_size(),
                         loaded_dataset.get_dimension(), distance_type);
  swarm::Graph graph(loaded_graph.get_graph(), loaded_graph.get_dataset_size(),
                     loaded_graph.get_max_degree());
  swarm::BeamSearch searcher(&dataset, &graph);
  searcher.set_params(k, beam_width, max_steps, max_neighbors, max_beam_width);
  searcher.spawn_threads(num_threads);

  const size_t available_queries = loaded_dataset.get_num_queries();
  const size_t query_count =
      num_queries == 0 ? available_queries : std::min(num_queries, available_queries);
  std::vector<const float*> queries = loaded_dataset.get_queries(query_count);
  std::vector<std::vector<swarm::pair_t>> results;
  std::vector<double> latencies;

  if (warmup_queries > 0) {
    std::vector<const float*> warmup =
        loaded_dataset.get_queries(std::min(warmup_queries, available_queries));
    searcher.search(warmup, results, latencies);
  }

  searcher.enable_profiling(profile);
  const auto wall_start = std::chrono::steady_clock::now();
  searcher.search(queries, results, latencies);
  const auto wall_end = std::chrono::steady_clock::now();

  const double wall_seconds = std::chrono::duration<double>(wall_end - wall_start).count();
  const double throughput = queries.size() / wall_seconds;
  const double average_latency =
      std::accumulate(latencies.begin(), latencies.end(), 0.0) / latencies.size();
  const double recall =
      groundtruth_path.empty() ? -1.0 : loaded_dataset.compute_recall(results, k);

  size_t total_distances = 0;
  size_t total_explored = 0;
  size_t total_visited_attempts = 0;
  size_t total_visited = 0;
  uint64_t total_query_ns = 0;
  uint64_t total_distance_ns = 0;
  uint64_t total_visited_list_ns = 0;
  uint64_t total_beam_ns = 0;
  for (const swarm::BeamSearchStats& stats : searcher.get_query_stats()) {
    total_distances += stats.distance_computations;
    total_explored += stats.explored_nodes;
    total_visited_attempts += stats.visited_attempts;
    total_visited += stats.visited_nodes;
    total_query_ns += stats.query_ns;
    total_distance_ns += stats.distance_ns;
    total_visited_list_ns += stats.visited_list_ns;
    total_beam_ns += stats.beam_ns;
  }
  const double time_denominator =
      total_query_ns == 0 ? 1.0 : static_cast<double>(total_query_ns);
  const double distance_time_pct =
      profile ? 100.0 * total_distance_ns / time_denominator : 0.0;
  const double visited_list_time_pct =
      profile ? 100.0 * total_visited_list_ns / time_denominator : 0.0;
  const double beam_time_pct =
      profile ? 100.0 * total_beam_ns / time_denominator : 0.0;
  const uint64_t accounted_ns =
      total_distance_ns + total_visited_list_ns + total_beam_ns;
  const uint64_t other_compute_ns =
      total_query_ns > accounted_ns ? total_query_ns - accounted_ns : 0;
  const double other_compute_time_pct =
      profile ? 100.0 * other_compute_ns / time_denominator : 0.0;
  const double visited_list_ns_per_attempt =
      total_visited_attempts == 0
          ? 0.0
          : static_cast<double>(total_visited_list_ns) / total_visited_attempts;

  const std::filesystem::path parent = std::filesystem::path(output_path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  std::ofstream output(output_path);
  if (!output) throw std::runtime_error("Could not open output file: " + output_path);
  output << std::fixed << std::setprecision(6);
  output
      << "Algorithm,Threads Per Query,Num Threads,Throughput,Ave Latency,"
         "Ave Distances,Ave Explored,Ave Visited,Ave Visited Attempts,"
         "Visited Collision Rate,Recall,distance_time_pct,visited_list_time_pct,"
         "beam_time_pct,visited_list_ns_per_attempt,atomic_time_pct,"
         "merge_wait_time_pct,merge_time_pct,barrier_time_pct,"
         "other_compute_time_pct,Beam Width,Max Beam Width,Max Steps,"
         "Max Neighbors,Num Queries\n";
  output << "BEAM,1," << num_threads << "," << throughput << "," << average_latency << ","
         << static_cast<double>(total_distances) / queries.size() << ","
         << static_cast<double>(total_explored) / queries.size() << ","
         << static_cast<double>(total_visited) / queries.size() << ","
         << static_cast<double>(total_visited_attempts) / queries.size() << ","
         << (total_visited_attempts == 0
                 ? 0.0
                 : static_cast<double>(total_visited_attempts - total_visited) /
                       total_visited_attempts)
         << "," << recall << "," << distance_time_pct << ","
         << visited_list_time_pct << "," << beam_time_pct << ","
         << visited_list_ns_per_attempt << ",0,0,0,0,"
         << other_compute_time_pct << ","
         << beam_width << "," << (max_beam_width == 0 ? beam_width : max_beam_width)
         << "," << max_steps << "," << max_neighbors << "," << queries.size() << "\n";

  std::cout << std::fixed << std::setprecision(6)
            << "Throughput: " << throughput << " queries/s\n"
            << "Average latency: " << average_latency << " ms\n"
            << "Average distances: "
            << static_cast<double>(total_distances) / queries.size() << "\n"
            << "Average explored: "
            << static_cast<double>(total_explored) / queries.size() << "\n"
            << "Average visited: "
            << static_cast<double>(total_visited) / queries.size() << "\n"
            << "Average visited attempts: "
            << static_cast<double>(total_visited_attempts) / queries.size() << "\n";
  if (profile) {
    std::cout << "Distance time: " << distance_time_pct << "%\n"
              << "Visited-list time: " << visited_list_time_pct << "% ("
              << visited_list_ns_per_attempt << " ns/attempt)\n"
              << "Beam time: " << beam_time_pct << "%\n"
              << "Other compute time: " << other_compute_time_pct << "%\n";
  } else {
    std::cout << "Detailed timing: disabled (use --profile to enable)\n";
  }
  if (recall >= 0.0) std::cout << "Recall@" << k << ": " << recall << "\n";
  std::cout << "Wrote " << output_path << "\n";
  return 0;
}
