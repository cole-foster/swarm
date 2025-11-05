// Cole Foster
// Testing the success of swarm search

#include <algorithm>
#include <chrono>
#include <fstream>
#include <vector>

#include <swarm/eval.hpp>
#include <swarm/swarm-search.hpp>
using namespace swarm;

int main(int argc, char** argv) {

  size_t num_threads_per_team = 1;
  if (argc > 1) num_threads_per_team = std::atoi(argv[1]);
  size_t num_teams = 1;
  if (argc > 2) num_teams = std::atoi(argv[2]);
  std::string search_type = "v";
  if (argc > 3) search_type = std::string(argv[3]); // i: independent, e: explored, b: beam, v:visited
  size_t k = 1;
  if (argc > 4) k = std::atoi(argv[4]);
  size_t max_tally = 0;
  if (argc > 5) max_tally = std::atoi(argv[5]);

  // this will be the input
  DatasetName dataset_name = DatasetName::MSSPACEV1M;
  std::string dataset_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";
  std::string queries_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/query.i8bin";
  std::string gt_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/msspacev-gt-1M";

  GraphName graph_name = GraphName::hnsw;
  std::string graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-48-e-800.graph";
  // GraphName graph_name = GraphName::custom;
  // std::string graph_path = "/users/cfoste18/scratch/ICDE/graph-MSSPACEV1M-d-64.bin";

  // load the dataset
  Dataset dataset(dataset_name, dataset_path);
  dataset.print_info();

  // load the graph
  printf("Loading graph from: %s\n", graph_path.c_str());
  Graph graph(graph_path);
  graph.print_info();

  // load the queries
  Eval eval(&dataset);
  std::vector<const data_t*> queries = eval.load_queries(queries_path);
  size_t testset_size = eval.get_num_queries();
  // testset_size = 100;
  // queries.resize(testset_size);

  // load the gt
  eval.load_groundtruth(gt_path);

  // okay, now perform the search
  printf("Swarm Search...\n");

  printf("Num Queries, k, Num Threads, Num Teams, Beam Width, Tally, Ave latency (ms), Throughput, Recall@%lu\n", k);
  SwarmSearch searcher(&dataset, &graph);
  searcher.spawn_threads(num_threads_per_team, num_teams);

  // search over many beam widths
  std::vector<uint> vec_beam_size = {1, 1, 2, 4, 6, 8};
    for (uint b = 10; b < 32; b += 2) 
        vec_beam_size.push_back(b);
    for (uint b = 32; b < 72; b += 4) 
        vec_beam_size.push_back(b);
    for (uint b = 72; b < 128; b += 8) 
        vec_beam_size.push_back(b);
    for (uint b = 128; b < 256; b += 16) 
        vec_beam_size.push_back(b);
    for (uint b = 256; b < 1024; b += 32) 
        vec_beam_size.push_back(b);
  for (auto beam_width : vec_beam_size) {
    searcher.set_params(k, beam_width, max_tally);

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

    // measure ave latency
    double ave_lat = 0;
    for (size_t q = 0; q < testset_size; q++) {
      ave_lat += vec_latencies[q];
    }
    ave_lat /= (double)testset_size;

    // measure recall@k
    double recall = eval.measure_recall_duplicates_slow(vec_results, k);
    printf("%lu, %lu, %lu, %lu, %lu, %lu, %.4f, %.2f, %.4f\n", testset_size, k, num_threads_per_team, num_teams, beam_width, max_tally,
           ave_lat * 1000, throughput, recall);
  }
  searcher.kill_threads();

  return 0;
}
