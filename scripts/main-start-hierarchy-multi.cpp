// Cole Foster
// Testing the success of swarm search

#include <CLI11.hpp>
#include <algorithm>
#include <random>
#include <chrono>
#include <fstream>
#include <omp.h>
#include <swarm/eval.hpp>
#include <swarm/swarm-search.hpp>
#include <vector>

using namespace swarm;

// dataset params
Dataset* dataset;

void load_graph_hierarchy(std::string path, std::vector<std::vector<index_t>>& graph, std::vector<index_t>& pivots);
std::vector<std::vector<index_t>> select_gt(const std::vector<index_t>& pivots, std::vector<const data_t*> queries, size_t num_starts);

int main(int argc, char** argv) {
  CLI::App app{"testing impact of start nodes"};
  argv = app.ensure_utf8(argv);
  srand(14);

  // dataset / graph input
  DatasetName dataset_name = DatasetName::MSSPACEV1M;
  std::string dataset_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";
  std::string queries_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/query.i8bin";
  std::string gt_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/msspacev-gt-1M";
  // std::string graph_path = "/users/cfoste18/scratch/ICDE/graph-MSSPACEV1M-d-64.bin";
  std::string graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-48-e-800.graph";

  // test parameters
  size_t num_threads_per_team = 1;   // number of threads to use
  app.add_option("-p", num_threads_per_team, "num_threads_per_team");
  size_t num_teams = 1;
  app.add_option("-t", num_teams, "num_teams");
  std::string search_type = "v";
  size_t k = 1;
  app.add_option("-k", k, "k");
  int min_beam_width = 1;
  app.add_option("-b", min_beam_width, "min_beam_width");

  // We are going to enter one hierarchy path
  std::string top_graph_path_base = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-10000-hnsw-M-48-e-800-id-"; // 0.graph
  app.add_option("-G", top_graph_path_base, "top_graph_path_base (without id.graph)");
  std::vector<size_t> vec_beam_width_top = {1, 1, 2, 4, 8};
  app.add_option("-B", vec_beam_width_top, "vec_beam_width_top");
  CLI11_PARSE(app, argc, argv);

  double recall_threshold = 0.99;
  const size_t num_starts = 32;

  // prep beam widths
  std::vector<size_t> vec_bw = {1, 1};
  for (size_t b = 2; b < 64; b += 2) vec_bw.push_back(b);
  for (size_t b = 64; b < 128; b += 4) vec_bw.push_back(b);
  for (size_t b = 128; b <= 256; b += 8) vec_bw.push_back(b);

  // load the dataset
  dataset = new Dataset(dataset_name, dataset_path);
  dataset->print_info();

  // load the graph
  printf("Loading graph from: %s\n", graph_path.c_str());
  Graph* graph = new Graph(graph_path);
  graph->print_info();

  // load the queries
  Eval eval(dataset);
  std::vector<const data_t*> queries = eval.load_queries(queries_path);
  size_t testset_size = 5000; // eval.get_num_queries();
  queries.resize(testset_size);

  // load the gt
  eval.load_groundtruth(gt_path);

  // loading the top layer stuff
  printf("Initializing top layer of hierarchy\n");
  std::vector<index_t> top_starts;
  std::vector<index_t> pivots;
  std::vector<std::vector<index_t>> pivot_graph;
  Graph* graph_top;
  printf(" * initializing the top layer graph\n");
  {
    for (size_t m = 0; m < num_threads_per_team; m++) {
        std::string top_graph_path = top_graph_path_base + std::to_string(m) + ".graph";
        std::vector<index_t> local_pivots;
        std::vector<std::vector<index_t>> local_pivot_graph;
        load_graph_hierarchy(top_graph_path, local_pivot_graph, local_pivots);
        pivots.insert(pivots.end(), local_pivots.begin(), local_pivots.end());
        pivot_graph.insert(pivot_graph.end(), local_pivot_graph.begin(), local_pivot_graph.end());

        // select a single start node from each:
        {
            size_t start_id = rand() % local_pivots.size();
            top_starts.push_back(local_pivots[start_id]);
        }
    }
    size_t num_pivots = pivots.size();
    printf(" * num_pivots=%lu\n", num_pivots);

    // get max degree
    size_t max_degree_top = 0;
    for (const auto& n : pivot_graph) {
      if (n.size() > max_degree_top) max_degree_top = n.size();
    }
    graph_top = new Graph(dataset->get_dataset_size(), max_degree_top);
    for (size_t i = 0; i < num_pivots; i++ ) {
      index_t pivot_id = pivots[i];
      graph_top->set_neighbors(pivot_id, pivot_graph[i]);
    }
    graph_top->print_info();
  }


  // MARK: RAND
  printf("Searching, with top layer graph\n");
  printf("Num Queries, starts, Threads, #Pivs, Top Beam Width, Top Hops, Top Distances, ");
  printf("k, Beam Width, Hops, Distances, Throughput, Latency (ms), Recall@%lu\n", k);
  {
    SwarmSearch searcher(dataset, graph);
    searcher.set_top_layer_graph(graph_top);
    for (size_t m = 0; m < num_starts; m++) {
      searcher.set_start_nodes_top(m, {top_starts[m]});
    }
    searcher.spawn_threads(num_threads_per_team, num_teams);

    // vary the search type on top
    for (size_t beam_width_top : vec_beam_width_top) {
      searcher.set_params_top(num_threads_per_team, beam_width_top);

      // find the minimum beam width reaching 99% recall
      for (size_t beam_width : vec_bw) {
        if ((int) beam_width < min_beam_width) continue;

        // initialize the search
        size_t max_tally = num_threads_per_team; // num_threads_per_team;
        searcher.set_params(k, beam_width, max_tally);
        searcher.metrics_distance_computations_ = 0;
        searcher.metrics_hops_ = 0;
        searcher.metrics_distance_computations_top_ = 0;
        searcher.metrics_hops_top_ = 0;

        // prepare results
        std::vector<std::vector<pair_t>> vec_results(testset_size);
        std::vector<double> vec_latencies(testset_size);

        // search!!
        auto tstart = std::chrono::high_resolution_clock::now();
        searcher.search_hierarchy_multi(queries, vec_results, vec_latencies);
        auto tend = std::chrono::high_resolution_clock::now();
        double total_time = std::chrono::duration_cast<std::chrono::duration<double>>(tend - tstart).count();
        double throughput = (double)testset_size / total_time;

        // metrics
        double ave_hops = (double)searcher.metrics_hops_.load() / (double)testset_size;
        double ave_distances = (double)searcher.metrics_distance_computations_.load() / (double)testset_size;
        double ave_hops_top = (double)searcher.metrics_hops_top_.load() / (double)testset_size;
        double ave_distances_top = (double)searcher.metrics_distance_computations_top_.load() / (double)testset_size;

        // measure ave latency
        double ave_lat = 0;
        for (size_t q = 0; q < testset_size; q++) {
          ave_lat += vec_latencies[q];
        }
        ave_lat /= (double)testset_size;

        // measure recall@k
        double recall = eval.measure_recall_duplicates_slow(vec_results, k);
        if (recall < recall_threshold) continue;

        // report results
        // printf("Num Queries, starts, Threads, #Pivs, Top Beam Width, Top Hops, Top Distances, ");
        // printf("k, Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
        printf("%lu, %lu, %lu, %lu, %lu, %.2f, %.2f, ", testset_size, num_starts, num_threads_per_team, pivots.size(), beam_width_top, ave_hops_top, ave_distances_top);
        printf("%lu, %lu, %.2f, %.2f, %.4f, %.4f, %.4f\n", k, beam_width, ave_hops, ave_distances, throughput, ave_lat * 1000, recall);
        break;
        min_beam_width = beam_width - 16;
      }
    }

    // shutdown the threads
    searcher.kill_threads();
  }


  delete graph_top;
  delete graph;
  delete dataset;
  return 0;
}


void load_graph_hierarchy(std::string path, std::vector<std::vector<index_t>>& graph, std::vector<index_t>& pivots) {

  // Open the file for reading
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // save the num_pivots
  index_t nr;
  input_file.read(reinterpret_cast<char*>(&nr), sizeof(nr));
  graph.resize(nr);

  // save the graph and stuff
  pivots.clear();
  for (size_t i = 0; i < (size_t)nr; i++) {
    index_t pivot;
    input_file.read(reinterpret_cast<char*>(&pivot), sizeof(index_t));
    pivots.push_back(pivot);

    // read the num neighbors
    index_t num_neighbors;
    input_file.read(reinterpret_cast<char*>(&num_neighbors), sizeof(index_t));

    // read the neighbors
    graph[i].clear();
    graph[i].resize(num_neighbors);
    input_file.read(reinterpret_cast<char*>(graph[i].data()), num_neighbors * sizeof(index_t));
  }

  // Close the file
  input_file.close();
  return;
}



std::vector<std::vector<index_t>> select_gt(const std::vector<index_t>& pivots, std::vector<const data_t*> queries, size_t num_starts) {
  std::vector<std::vector<index_t>> start_nodes_per_query;

  // for each query, select the `num_starts` closest pivots
  size_t testset_size = queries.size();
  start_nodes_per_query.resize(testset_size);

  #pragma omp parallel for
  for (index_t q = 0; q < testset_size; q++) {
    Beam pq(num_starts);

    // collect the top nodes
    const data_t* query_ptr = queries[q];
    for (index_t pivot : pivots) {
      float dist = dataset->compute_distance(query_ptr, pivot);
      pq.insert(pivot, dist);
    }

    // save
    start_nodes_per_query[q].clear();
    for (size_t i = 0; i < pq.size(); i++) {
      start_nodes_per_query[q].push_back(pq.at(i)->id);
    }
  }

  return start_nodes_per_query;
}