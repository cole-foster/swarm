// Cole Foster
// Testing the success of beam search

#include <algorithm>
#include <chrono>
#include <fstream>
#include <vector>

#include <datasets.hpp>
#include <graphs.hpp>
#include <swarm/beam-search.hpp>
using namespace swarm;

int main(int argc, char** argv) {
  uint num_threads = 1;
  if (argc > 1) num_threads = (uint)std::atoi(argv[1]);

  // this will be the input
  std::string dataset_name = "MSSPACEV1M";
  std::string dataset_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";
  std::string queries_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/query.i8bin";
  std::string gt_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/msspacev-gt-1M";

  std::string graph_name = "HNSW";
  std::string graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-32-e-100.graph";
  // GraphName graph_name = GraphName::custom;
  // std::string graph_path = "/users/cfoste18/scratch/ICDE/graph-MSSPACEV1M-d-64.bin";

  /* load the dataset and graph from file */
  datasets::Dataset<float> DS;
  DS.load_dataset(datasets::to_DatasetName(dataset_name), dataset_path);
  DS.print_info();
  DS.load_queries(datasets::to_DatasetName(dataset_name), queries_path);
  DS.load_groundtruth(datasets::to_DatasetName(dataset_name), gt_path);
  graphs::Graph G;
  G.load(graph_path, graphs::to_GraphName(graph_name));

  /* initialize the datasets and graphs for swarm */
  swarm::DistanceType dt = swarm::DistanceType::L2;
  if (DS.get_distance_type() == datasets::DistanceType::IP) {
    dt = swarm::DistanceType::IP;
  }
  Dataset dataset(DS.get_data_ptr(), DS.get_dataset_size(), DS.get_dimension(), dt);
  dataset.print_info();
  Graph graph(G.get_graph(), G.get_dataset_size(), G.get_max_degree());
  graph.print_info();

  // load the queries
  size_t k = 1;
  std::vector<const data_t*> queries = DS.get_queries();
  size_t testset_size = queries.size();

  // okay, now perform the search
  printf("Beam Search...\n");

  printf("Num Queries, Threads Per Query, Num Threads, Beam Width, Total Time (s), Throughput, Recall@%u\n", (uint)k);
  BeamSearch searcher(&dataset, &graph);
  searcher.spawn_threads(num_threads);
  std::vector<size_t> vec_bw = {1, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
  // std::vector<size_t> vec_bw = {1, 128, 256, 512, 1024};
  for (auto beam_width : vec_bw) {
    searcher.set_params(k, beam_width);

    // prepare query
    std::vector<std::vector<pair_t>> vec_res(testset_size);
    std::vector<double> vec_latencies(testset_size);

    // loop
    auto tstart = std::chrono::high_resolution_clock::now();
    searcher.search(queries, vec_res, vec_latencies);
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
    double recall = DS.compute_recall(vec_res, k);
    printf("%lu, %lu, %lu, %lu, %.4f, %.2f, %.4f\n", testset_size, 1, num_threads, beam_width, ave_lat * 1000, throughput,
           recall);
  }
  searcher.kill_threads();

  return 0;
}
