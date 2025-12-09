// Cole Foster
// Testing the success of swarm search

#include <algorithm>
#include <chrono>
#include <fstream>
#include <vector>
#include <CLI11.hpp>

#include <datasets.hpp>
#include <swarm/swarm-search.hpp>
using namespace swarm;

int main(int argc, char** argv) {
  CLI::App app{"evaluating swarm search"};
  argv = app.ensure_utf8(argv);

  // this will be the input
  std::string dataset_name = "MSSPACEV1M";
  std::string dataset_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";
  std::string queries_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/query.i8bin";
  std::string gt_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/msspacev-gt-1M";
  // std::string graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-48-e-800.graph";
  std::string graph_path = "/users/cfoste18/scratch/ICDE/graph-MSSPACEV1M-d-64.bin";
  // std::string graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-48-e-800.graph";


  // test parameters
  size_t num_threads_per_team = 1;
  app.add_option("--num_threads", num_threads_per_team, "num_threads_per_team");
  size_t num_teams = 1;
  app.add_option("--num_teams", num_teams, "num_teams");
  std::string search_type = "v";
  app.add_option("-s", search_type, "i: independent, e: explored, b: beam, v:visited");
  std::vector<uint> vec_beam_width = {1, 1, 2, 4, 8, 16, 32, 64, 128};
  app.add_option("--vec_b", vec_beam_width, "vec_num_threads_per_team");
  size_t k = 1;
  app.add_option("-k", k, "k");
  size_t max_tally = 0;
  app.add_option("--max_tally", max_tally, "max_tally");
  CLI11_PARSE(app, argc, argv);
  if (max_tally == 0) max_tally = num_threads_per_team; 

  /* load dataset */
  datasets::Dataset<float> DS;
  DS.load_dataset(datasets::to_DatasetName(dataset_name), dataset_path);
  DS.print_info();
  DS.load_queries(datasets::to_DatasetName(dataset_name), queries_path);
  DS.load_groundtruth(datasets::to_DatasetName(dataset_name), gt_path);

  // load the dataset
  swarm::DistanceType dist_type = swarm::DistanceType::L2;
  Dataset dataset(DS.get_data_ptr(), DS.get_dataset_size(), DS.get_dimension(), dist_type);
  dataset.print_info();

  // load the graph
  printf("Loading graph from: %s\n", graph_path.c_str());
  Graph graph(graph_path);
  graph.print_info();

  // load the queries
  std::vector<const data_t*> queries = DS.get_queries();
  size_t testset_size = queries.size();

  // okay, now perform the search
  printf("Swarm Search...\n");
  printf("Num Queries, k, Num Threads, Num Teams, Beam Width, Tally, Hops, Distances, Bandwidth (MB/s), Latency (ms), Throughput, Recall@%lu\n", k);
  SwarmSearch searcher(&dataset, &graph);
  searcher.spawn_threads(num_threads_per_team, num_teams);

  // search over many beam widths
  for (auto beam_width : vec_beam_width) {
    searcher.set_params(k, beam_width, max_tally);
    searcher.metrics_distance_computations_ = 0;
    searcher.metrics_hops_ = 0;

    // prepare results
    std::vector<std::vector<pair_t>> vec_results(testset_size);
    std::vector<double> vec_latencies(testset_size);

    // search!!
    auto tstart = std::chrono::high_resolution_clock::now();
    if (search_type == "i") {
      searcher.search_independent(queries, vec_results, vec_latencies);
    } else if (search_type == "e") {
      searcher.search_explored(queries, vec_results, vec_latencies);
    } else if (search_type == "b") {
      searcher.search_beam(queries, vec_results, vec_latencies);
    } else if (search_type == "v") {
      searcher.search_visited(queries, vec_results, vec_latencies);
    } else {
      throw std::runtime_error("unknown search option: " + search_type);
    }
    auto tend = std::chrono::high_resolution_clock::now();
    double total_time = std::chrono::duration_cast<std::chrono::duration<double>>(tend - tstart).count();
    double throughput = (double)testset_size / total_time;

    // metrics
    double ave_hops = (double)searcher.metrics_hops_.load() / (double)testset_size;
    size_t total_distances = searcher.metrics_distance_computations_.load();
    double ave_distances = (double) total_distances / (double)testset_size;
    size_t total_bytes = total_distances * dataset.get_dimension() * sizeof(data_t);
    double bandwidth_bps = (double) total_bytes / (double) total_time;
    double bandwidth_mbps = bandwidth_bps / 1024 / 1024;

    // measure ave latency
    double ave_lat = 0;
    for (size_t q = 0; q < testset_size; q++) {
      ave_lat += vec_latencies[q];
    }
    ave_lat /= (double)testset_size;

    // measure recall@k
    double recall = DS.compute_recall(vec_results, k);
    printf("%lu, %lu, %lu, %lu, %lu, %lu, %.2f, %.2f, %.3f, %.4f, %.2f, %.4f\n", testset_size, k, num_threads_per_team, num_teams, beam_width, max_tally,
           ave_hops, ave_distances, bandwidth_mbps, ave_lat * 1000, throughput, recall);
  }
  searcher.kill_threads();

  return 0;
}
