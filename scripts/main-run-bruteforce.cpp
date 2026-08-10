// Parallel brute-force runner for comparison with Swarm Search.

#include <CLI11.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <datasets.hpp>
#include <stdexcept>
#include <string>
#include <swarm/swarm-search.hpp>
#include <vector>

#include "helper.hpp"

int main(int argc, char** argv) {
  for (int i = 0; i < argc; i++) std::printf("%s ", argv[i]);
  std::printf("\n");

  CLI::App app{"Parallel brute-force search"};

  std::string dataset_name;
  std::string dataset_path;
  std::string queries_path;
  std::string groundtruth_path;
  std::string output_directory;
  std::string method_name{"BRUTEFORCE"};
  size_t k = 10;
  size_t num_queries = 0;
  size_t warmup_queries = 1000;

  app.add_option("-D,--dataset_name", dataset_name, "name of the dataset, e.g., MSSPACEV1M, MSSPACEV10M")->required();
  app.add_option("-P,--dataset_path", dataset_path, "path to the dataset")->required();
  app.add_option("-Q,--queries_path", queries_path, "path to the queries")->required();
  app.add_option("--gt_path", groundtruth_path, "path to the ground truth")->required();
  app.add_option("-T,--num_queries", num_queries, "0 uses all queries");
  app.add_option("--warmup_queries", warmup_queries, "number of queries to run before measurement");
  app.add_option("-o", output_directory, "output directory for the CSV");
  app.add_option("--method", method_name, "method name for saving results");
  app.add_option("-k", k, "k for k-nearest-neighbor search");
  std::vector<size_t> vec_num_threads_per_team = {1};
  app.add_option("-m,--num_threads", vec_num_threads_per_team, "vec num_threads_per_team");
  std::vector<size_t> vec_num_teams = {1};
  app.add_option("-t,--num_teams", vec_num_teams, "vec num_teams");
  CLI11_PARSE(app, argc, argv);

  const auto dataset_kind = datasets::to_DatasetName(dataset_name);
  if (dataset_kind == datasets::DatasetName::NONE) {
    throw std::runtime_error("Unrecognized dataset name: " + dataset_name);
  }

  std::printf("Loading dataset...\n");
  std::fflush(stdout);
  datasets::Dataset<float> loaded_dataset;
  loaded_dataset.load_dataset(dataset_kind, dataset_path);
  loaded_dataset.print_info();
  loaded_dataset.load_queries(dataset_kind, queries_path);
  loaded_dataset.load_groundtruth(dataset_kind, groundtruth_path);

  if (k > loaded_dataset.get_dataset_size()) {
    throw std::runtime_error("k cannot exceed the dataset size");
  }

  swarm::DistanceType distance_type = swarm::DistanceType::L2;
  if (loaded_dataset.get_distance_type() == datasets::DistanceType::IP) {
    distance_type = swarm::DistanceType::IP;
  }
  swarm::Dataset dataset(loaded_dataset.get_data_ptr(), loaded_dataset.get_dataset_size(),
                         loaded_dataset.get_dimension(), distance_type);
  dataset.print_info();

  // Brute force never reads graph data, so no graph is loaded for this runner.
  swarm::SwarmSearch searcher(&dataset, nullptr);
  searcher.SP_.k = k;

  const size_t available_queries = loaded_dataset.get_num_queries();
  const size_t query_count = num_queries == 0 ? available_queries : std::min(num_queries, available_queries);
  if (query_count == 0) {
    throw std::runtime_error("No queries are available to search");
  }

  /* iterate through all options */
  size_t num_iters = std::min(vec_num_threads_per_team.size(), vec_num_teams.size());
  for (size_t ii = 0; ii < num_iters; ii++) {
    size_t num_threads = vec_num_threads_per_team[ii];
    size_t num_teams = vec_num_teams[ii];
    searcher.spawn_threads(num_threads, num_teams); 

    std::vector<std::vector<swarm::pair_t>> results;
    std::vector<double> latencies;
    if (warmup_queries > 0) {
      const size_t warmup_count = std::min(warmup_queries, available_queries);
      std::vector<const float*> warmup = loaded_dataset.get_queries(warmup_count);
      searcher.search_bruteforce(warmup, results, latencies);
    }

    std::vector<const float*> queries = loaded_dataset.get_queries(query_count);
    searcher.metrics_distance_computations_.store(0);
    searcher.metrics_hops_.store(0);
    searcher.metrics_distance_computations_top_.store(0);
    searcher.metrics_hops_top_.store(0);

    const auto start = std::chrono::high_resolution_clock::now();
    searcher.search_bruteforce(queries, results, latencies);
    const auto end = std::chrono::high_resolution_clock::now();

    const double total_time = std::chrono::duration<double>(end - start).count();
    const double throughput = static_cast<double>(query_count) / total_time;
    const double recall = loaded_dataset.compute_recall(results, k);
    const double average_distances =
        static_cast<double>(searcher.metrics_distance_computations_.load()) / static_cast<double>(query_count);
    const double average_hops = static_cast<double>(searcher.metrics_hops_.load()) / static_cast<double>(query_count);

    helper::Results output(dataset_name, k, 1.0, "FULL-SCAN", method_name);
    const std::string header = output.init_results_file(output_directory);
    std::printf("%s\n", header.c_str());

    output.latencies = latencies;
    output.compute_latency_percentiles();
    output.ave_recall = recall;
    output.throughput = throughput;
    output.ave_distances = average_distances;
    output.ave_hops = average_hops;

    const std::string search_params_id = method_name + "-w-" + std::to_string(num_threads) + "-t-" + std::to_string(num_teams);
    const std::string row = output.save_results_row(search_params_id);
    std::printf("%s\n", row.c_str());
    std::fflush(stdout);
  }

  return 0;
}
