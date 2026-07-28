// Detailed profiler for the single-stage SwarmSearch::search() path.

#include <algorithm>
#include <chrono>
#include <cmath>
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
#include <swarm/swarm-search.hpp>

namespace {

constexpr double NS_TO_MS = 1.0e-6;

double percentile(const std::vector<double>& values, double pct) {
  if (values.empty()) return 0.0;
  std::vector<double> sorted = values;
  std::sort(sorted.begin(), sorted.end());
  const double position = std::clamp(pct, 0.0, 100.0) * 0.01 * (sorted.size() - 1);
  const size_t low = static_cast<size_t>(std::floor(position));
  const size_t high = static_cast<size_t>(std::ceil(position));
  if (low == high) return sorted[low];
  const double alpha = position - low;
  return sorted[low] * (1.0 - alpha) + sorted[high] * alpha;
}

double other_compute_ms(const swarm::ThreadProfile& profile) {
  const uint64_t accounted =
      profile.distance_ns + profile.visited_list_ns + profile.beam_ns +
      profile.atomic_ns + profile.merge_wait_ns + profile.merge_ns +
      profile.barrier_ns;
  return static_cast<double>(profile.query_ns > accounted ? profile.query_ns - accounted : 0) * NS_TO_MS;
}

void prepare_output_parent(const std::string& prefix) {
  const std::filesystem::path parent = std::filesystem::path(prefix).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
}

}  // namespace

int main(int argc, char** argv) {
  CLI::App app{"Profile the single-stage SwarmSearch::search() implementation"};

  std::string dataset_name;
  std::string dataset_path;
  std::string queries_path;
  std::string groundtruth_path;
  std::string graph_name;
  std::string graph_path;
  std::string output_prefix{"swarm-profile"};

  size_t k = 10;
  size_t num_queries = 1000;
  size_t warmup_queries = 0;
  size_t num_threads_per_team = 1;
  size_t num_teams = 1;
  size_t beam_width = 32;
  size_t max_beam_width = 0;
  size_t max_steps = 10000;
  size_t max_neighbors = 0;
  size_t max_tally = 0;
  bool no_profile = false;

  app.add_option("-D,--dataset_name", dataset_name, "Dataset name understood by datasets.hpp")->required();
  app.add_option("-P,--dataset_path", dataset_path, "Base-vector file")->required();
  app.add_option("-Q,--queries_path", queries_path, "Query-vector file")->required();
  app.add_option("--gt_path", groundtruth_path, "Optional ground-truth file for recall");
  app.add_option("--gn,--graph_name", graph_name, "Graph format, e.g. VAMANA or HNSW")->required();
  app.add_option("-G,--graph_path", graph_path, "Graph file")->required();
  app.add_option("-o,--output_prefix", output_prefix,
                 "Output prefix; writes <prefix>-summary.csv, -queries.csv, and -threads.csv");

  app.add_option("-k", k, "Number of returned neighbors");
  app.add_option("-T,--num_queries", num_queries, "Queries to profile; 0 means all queries");
  app.add_option("--warmup_queries", warmup_queries, "Unprofiled warm-up queries");
  app.add_option("-m,--num_threads_per_team", num_threads_per_team,
                 "Workers cooperating on each query")->required();
  app.add_option("-t,--num_teams", num_teams, "Independent query teams");
  app.add_option("-b,--beam_width", beam_width, "Search beam width")->required();
  app.add_option("--max_beam_width", max_beam_width,
                 "Maximum candidate beam size; 0 uses beam_width");
  app.add_option("--max_steps", max_steps, "Maximum expansions attempted by each worker");
  app.add_option("--max_neighbors", max_neighbors, "Neighbors inspected per expansion; 0 means all");
  app.add_option("-M,--max_tally", max_tally, "Team tally termination threshold; 0 disables it");
  app.add_flag("--no-profile", no_profile,
               "Disable fine-grained timing and run only throughput/latency measurement");
  CLI11_PARSE(app, argc, argv);
  const bool profile_enabled = !no_profile;

  if (num_threads_per_team == 0 || num_teams == 0) {
    throw std::runtime_error("num_threads_per_team and num_teams must both be positive");
  }
  if (k == 0 || beam_width == 0) {
    throw std::runtime_error("k and beam_width must both be positive");
  }

  const datasets::DatasetName dataset_kind = datasets::to_DatasetName(dataset_name);
  const graphs::GraphName graph_kind = graphs::to_GraphName(graph_name);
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
  swarm::SwarmSearch searcher(&dataset, &graph);

  swarm::SwarmSearchParams params;
  params.k = k;
  params.k_top = k;
  params.beam_width = beam_width;
  params.max_beam_width = max_beam_width == 0 ? beam_width : max_beam_width;
  params.max_steps = max_steps;
  params.max_neighbors = max_neighbors;
  params.max_tally = max_tally;
  searcher.set_search_params(params);
  searcher.spawn_threads(num_threads_per_team, num_teams);

  const size_t available_queries = loaded_dataset.get_num_queries();
  const size_t profile_query_count =
      num_queries == 0 ? available_queries : std::min(num_queries, available_queries);
  std::vector<const float*> queries = loaded_dataset.get_queries(profile_query_count);
  if (queries.empty()) throw std::runtime_error("No queries were loaded");

  std::vector<std::vector<swarm::pair_t>> results;
  std::vector<double> latencies;

  if (warmup_queries > 0) {
    std::vector<const float*> warmup = loaded_dataset.get_queries(
        std::min(warmup_queries, available_queries));
    std::cout << "Running " << warmup.size() << " unprofiled warm-up queries...\n";
    searcher.search(warmup, results, latencies);
  }

  searcher.metrics_distance_computations_.store(0);
  searcher.metrics_hops_.store(0);
  searcher.enable_profiling(profile_enabled);
  std::cout << (profile_enabled ? "Profiling " : "Running ") << queries.size()
            << " queries with "
            << num_threads_per_team << " threads/team, " << num_teams
            << " team(s), and beam width " << beam_width << "...\n";
  const auto wall_start = std::chrono::steady_clock::now();
  searcher.search(queries, results, latencies);
  const auto wall_end = std::chrono::steady_clock::now();

  const double wall_seconds = std::chrono::duration<double>(wall_end - wall_start).count();
  const double recall = groundtruth_path.empty()
                            ? -1.0
                            : loaded_dataset.compute_recall(results, k);
  const std::vector<swarm::ThreadProfile>& profiles = searcher.get_thread_profiles();

  prepare_output_parent(output_prefix);
  std::ofstream thread_out(output_prefix + "-threads.csv");
  std::ofstream query_out(output_prefix + "-queries.csv");
  std::ofstream summary_out(output_prefix + "-summary.csv");
  if (!thread_out || !query_out || !summary_out) {
    throw std::runtime_error("Could not open profiling output files");
  }
  thread_out << std::fixed << std::setprecision(6);
  query_out << std::fixed << std::setprecision(6);
  summary_out << std::fixed << std::setprecision(6);

  thread_out
      << "query_id,team_id,thread_id,worker_id,query_latency_ms,thread_query_ms,"
         "init_phase_ms,search_phase_ms,distance_ms,visited_list_ms,beam_ms,"
         "atomic_ms,merge_wait_ms,merge_ms,barrier_ms,other_compute_ms,distance_computations,"
         "explored_nodes,visited_nodes,visited_attempts,visited_collisions,"
         "merge_candidates\n";
  query_out
      << "query_id,team_id,query_latency_ms,max_thread_ms,sum_thread_ms,"
         "sum_distance_ms,sum_visited_list_ms,sum_beam_ms,sum_atomic_ms,"
         "sum_merge_wait_ms,sum_merge_ms,"
         "sum_barrier_ms,sum_other_compute_ms,distance_computations,"
         "explored_nodes,visited_nodes,visited_attempts,visited_collisions\n";

  uint64_t total_thread_ns = 0;
  uint64_t total_distance_ns = 0;
  uint64_t total_visited_list_ns = 0;
  uint64_t total_beam_ns = 0;
  uint64_t total_atomic_ns = 0;
  uint64_t total_merge_wait_ns = 0;
  uint64_t total_merge_ns = 0;
  uint64_t total_barrier_ns = 0;
  size_t total_distances = 0;
  size_t total_explored = 0;
  size_t total_visited = 0;
  size_t total_attempts = 0;

  for (size_t q = 0; profile_enabled && q < queries.size(); q++) {
    double max_thread_ms = 0.0;
    double sum_thread_ms = 0.0;
    double sum_distance_ms = 0.0;
    double sum_visited_list_ms = 0.0;
    double sum_beam_ms = 0.0;
    double sum_atomic_ms = 0.0;
    double sum_merge_wait_ms = 0.0;
    double sum_merge_ms = 0.0;
    double sum_barrier_ms = 0.0;
    double sum_other_ms = 0.0;
    size_t query_distances = 0;
    size_t query_explored = 0;
    size_t query_visited = 0;
    size_t query_attempts = 0;
    size_t query_team = 0;

    for (size_t thread_id = 0; thread_id < num_threads_per_team; thread_id++) {
      const swarm::ThreadProfile& profile =
          profiles[q * num_threads_per_team + thread_id];
      if (!profile.valid) throw std::runtime_error("Missing per-thread profile record");

      const double thread_ms = profile.query_ns * NS_TO_MS;
      const double distance_ms = profile.distance_ns * NS_TO_MS;
      const double visited_list_ms = profile.visited_list_ns * NS_TO_MS;
      const double beam_ms = profile.beam_ns * NS_TO_MS;
      const double atomic_ms = profile.atomic_ns * NS_TO_MS;
      const double merge_wait_ms = profile.merge_wait_ns * NS_TO_MS;
      const double merge_ms = profile.merge_ns * NS_TO_MS;
      const double barrier_ms = profile.barrier_ns * NS_TO_MS;
      const double other_ms = other_compute_ms(profile);
      const size_t collisions = profile.visited_attempts - profile.visited_nodes;

      thread_out << q << "," << profile.team_id << "," << profile.thread_id << ","
                 << profile.worker_id << "," << latencies[q] << "," << thread_ms << ","
                 << profile.init_ns * NS_TO_MS << "," << profile.search_ns * NS_TO_MS << ","
                 << distance_ms << "," << visited_list_ms << "," << beam_ms << ","
                 << atomic_ms << "," << merge_wait_ms << ","
                 << merge_ms << "," << barrier_ms << "," << other_ms << ","
                 << profile.distance_computations << "," << profile.explored_nodes << ","
                 << profile.visited_nodes << "," << profile.visited_attempts << ","
                 << collisions << "," << profile.merge_candidates << "\n";

      query_team = profile.team_id;
      max_thread_ms = std::max(max_thread_ms, thread_ms);
      sum_thread_ms += thread_ms;
      sum_distance_ms += distance_ms;
      sum_visited_list_ms += visited_list_ms;
      sum_beam_ms += beam_ms;
      sum_atomic_ms += atomic_ms;
      sum_merge_wait_ms += merge_wait_ms;
      sum_merge_ms += merge_ms;
      sum_barrier_ms += barrier_ms;
      sum_other_ms += other_ms;
      query_distances += profile.distance_computations;
      query_explored += profile.explored_nodes;
      query_visited += profile.visited_nodes;
      query_attempts += profile.visited_attempts;

      total_thread_ns += profile.query_ns;
      total_distance_ns += profile.distance_ns;
      total_visited_list_ns += profile.visited_list_ns;
      total_beam_ns += profile.beam_ns;
      total_atomic_ns += profile.atomic_ns;
      total_merge_wait_ns += profile.merge_wait_ns;
      total_merge_ns += profile.merge_ns;
      total_barrier_ns += profile.barrier_ns;
      total_distances += profile.distance_computations;
      total_explored += profile.explored_nodes;
      total_visited += profile.visited_nodes;
      total_attempts += profile.visited_attempts;
    }

    query_out << q << "," << query_team << "," << latencies[q] << ","
              << max_thread_ms << "," << sum_thread_ms << "," << sum_distance_ms << ","
              << sum_visited_list_ms << "," << sum_beam_ms << ","
              << sum_atomic_ms << "," << sum_merge_wait_ms << "," << sum_merge_ms << ","
              << sum_barrier_ms << "," << sum_other_ms << "," << query_distances << ","
              << query_explored << "," << query_visited << "," << query_attempts << ","
              << query_attempts - query_visited << "\n";
  }

  if (!profile_enabled) {
    total_distances = searcher.metrics_distance_computations_.load();
    const size_t total_hops = searcher.metrics_hops_.load();
    const size_t initialization_hops = queries.size() * num_threads_per_team;
    total_explored =
        total_hops > initialization_hops ? total_hops - initialization_hops : 0;
  }

  const uint64_t accounted_ns =
      total_distance_ns + total_visited_list_ns + total_beam_ns + total_atomic_ns +
      total_merge_wait_ns + total_merge_ns + total_barrier_ns;
  const uint64_t total_other_ns =
      total_thread_ns > accounted_ns ? total_thread_ns - accounted_ns : 0;
  const double denominator = total_thread_ns == 0 ? 1.0 : static_cast<double>(total_thread_ns);
  const double visited_list_ns_per_attempt =
      total_attempts == 0
          ? 0.0
          : static_cast<double>(total_visited_list_ns) / total_attempts;
  const double mean_latency =
      std::accumulate(latencies.begin(), latencies.end(), 0.0) / latencies.size();

  summary_out
      << "dataset,profiling_enabled,num_queries,k,num_threads_per_team,num_teams,beam_width,"
         "max_beam_width,max_steps,max_neighbors,max_tally,recall,wall_seconds,"
         "throughput_qps,latency_mean_ms,latency_p50_ms,latency_p95_ms,"
         "latency_p99_ms,distance_computations_per_query,explored_nodes_per_query,"
         "visited_nodes_per_query,visited_attempts_per_query,visited_collision_rate,"
         "distance_time_pct,visited_list_time_pct,beam_time_pct,"
         "visited_list_ns_per_attempt,atomic_time_pct,merge_wait_time_pct,merge_time_pct,"
         "barrier_time_pct,other_compute_time_pct\n";
  summary_out
      << dataset_name << "," << (profile_enabled ? 1 : 0) << ","
      << queries.size() << "," << k << ","
      << num_threads_per_team << "," << num_teams << "," << beam_width << ","
      << params.max_beam_width << "," << max_steps << "," << max_neighbors << ","
      << max_tally << "," << recall << "," << wall_seconds << ","
      << queries.size() / wall_seconds << "," << mean_latency << ","
      << percentile(latencies, 50.0) << "," << percentile(latencies, 95.0) << ","
      << percentile(latencies, 99.0) << ","
      << static_cast<double>(total_distances) / queries.size() << ","
      << static_cast<double>(total_explored) / queries.size() << ","
      << static_cast<double>(total_visited) / queries.size() << ","
      << static_cast<double>(total_attempts) / queries.size() << ","
      << (total_attempts == 0 ? 0.0
                              : static_cast<double>(total_attempts - total_visited) / total_attempts)
      << "," << 100.0 * total_distance_ns / denominator
      << "," << 100.0 * total_visited_list_ns / denominator
      << "," << 100.0 * total_beam_ns / denominator
      << "," << visited_list_ns_per_attempt
      << "," << 100.0 * total_atomic_ns / denominator
      << "," << 100.0 * total_merge_wait_ns / denominator
      << "," << 100.0 * total_merge_ns / denominator
      << "," << 100.0 * total_barrier_ns / denominator
      << "," << 100.0 * total_other_ns / denominator << "\n";

  std::cout << std::fixed << std::setprecision(3)
            << "Throughput: " << queries.size() / wall_seconds << " queries/s\n"
            << "Latency (ms): mean=" << mean_latency
            << ", p50=" << percentile(latencies, 50.0)
            << ", p95=" << percentile(latencies, 95.0)
            << ", p99=" << percentile(latencies, 99.0) << "\n"
            << "Mean work/query: distances="
            << static_cast<double>(total_distances) / queries.size()
            << ", explored=" << static_cast<double>(total_explored) / queries.size()
            << ", visited=" << static_cast<double>(total_visited) / queries.size()
            << ", visited attempts=" << static_cast<double>(total_attempts) / queries.size()
            << "\n";
  if (recall >= 0.0) std::cout << "Recall@" << k << ": " << recall << "\n";
  if (profile_enabled) {
    std::cout << "Worker-time breakdown: distance="
              << 100.0 * total_distance_ns / denominator
              << "%, visited list=" << 100.0 * total_visited_list_ns / denominator
              << "% (" << visited_list_ns_per_attempt << " ns/attempt)"
              << ", beam=" << 100.0 * total_beam_ns / denominator
              << "%, tally atomics=" << 100.0 * total_atomic_ns / denominator
              << "%, merge wait=" << 100.0 * total_merge_wait_ns / denominator
              << "%, merge=" << 100.0 * total_merge_ns / denominator
              << "%, barrier=" << 100.0 * total_barrier_ns / denominator
              << "%, other compute=" << 100.0 * total_other_ns / denominator << "%\n";
  } else {
    std::cout << "Detailed profiling disabled; timing and visited-attempt fields are zero.\n";
  }
  std::cout << "Wrote " << output_prefix << "-{summary,queries,threads}.csv\n";

  return 0;
}
