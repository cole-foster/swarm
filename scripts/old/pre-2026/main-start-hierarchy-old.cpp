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
Graph* top_graph;
Dataset* top_dataset;

void load_graph_hierarchy(std::string path, std::vector<std::vector<index_t>>& graph, std::vector<index_t>& pivots);
std::vector<std::vector<index_t>> select_gt(const std::vector<index_t>& pivots, std::vector<const data_t*> queries, size_t num_starts);

int main(int argc, char** argv) {
  CLI::App app{"testing impact of start nodes"};
  argv = app.ensure_utf8(argv);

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
  std::string search_type = "v";
  size_t k = 1;
  app.add_option("-k", k, "k");
  int min_beam_width = 1;
  app.add_option("-b", min_beam_width, "min_beam_width");

  // We are going to enter one hierarchy path
  std::string top_graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-10000-hnsw-M-48-e-800-id-0.graph";
  app.add_option("-G", top_graph_path, "top_graph_path");
  std::vector<size_t> vec_beam_width_top = {1, 2, 4, 8};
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
  Graph graph(graph_path);
  graph.print_info();

  // load the queries
  Eval eval(dataset);
  std::vector<const data_t*> queries = eval.load_queries(queries_path);
  size_t testset_size = 5000; // eval.get_num_queries();
  queries.resize(testset_size);

  // load the gt
  eval.load_groundtruth(gt_path);

  // loading the top layer stuff
  printf("Initializing top layer of hierarchy\n");
  std::vector<index_t> pivots;
  std::vector<std::vector<index_t>> pivot_graph;
  printf(" * initializing the top layer graph\n");
  {
    load_graph_hierarchy(top_graph_path, pivot_graph, pivots);
    
    // print the max degree
    size_t num_pivots = pivots.size();
    size_t max_degree = 0, min_degree = num_pivots;
    double ave_degree = 0.0f;
    for (size_t i = 0; i < num_pivots; i++ ) {
      size_t deg = pivot_graph[i].size();
      if (deg > max_degree) max_degree = deg;
      if (deg < min_degree) min_degree = deg;
      ave_degree += (double) deg;
    }
    ave_degree /= (double) num_pivots;
    printf("Stats\n");
    printf(" * num_pivots: %lu\n", num_pivots);
    printf(" * degree (min/max/ave): %lu, %lu, %.2f\n", min_degree, max_degree, ave_degree);

    // create the graph with this 
    top_graph = new Graph(num_pivots, max_degree);
    for (size_t i = 0; i < num_pivots; i++ ) {
      top_graph->set_neighbors(i, pivot_graph[i]);
    }
    top_graph->print_info();

    size_t np = (size_t) pivots.size();
    size_t dim = dataset->get_dimension();
    data_t* top_data_ptr = new data_t[np * dim];
    for (size_t i = 0; i < np; i++ ) {
        index_t pivot_id = pivots[i];
        const data_t* pivot_ptr = dataset->get_index_data_ptr(pivot_id);
        memcpy(reinterpret_cast<char*>(top_data_ptr + i*dim), reinterpret_cast<const char*>(pivot_ptr), dim*sizeof(data_t));
    }
    top_dataset = new Dataset(top_data_ptr, np, dim, DistanceType::L2);
    delete top_data_ptr;
    top_dataset->print_info();
  }



  // MARK: RAND
  printf("Searching, varying search on top\n");
  printf("Num Queries, starts, Threads, #Pivs, Top Beam Width, Top Hops, Top Distances, Top Latency (ms), Top Recall@%u, ", num_starts);
  printf("k, Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
  {
    // get the start nodes that would be used with a top layer hierarchy of this size
    std::vector<std::vector<index_t>> start_nodes_rand;
    {
      SwarmSearch searcher(top_dataset, top_graph);
      start_nodes_rand = searcher.get_start_nodes();

      // convert to original indexes within dataset
      for (int i = 0; i < (int) start_nodes_rand.size(); i++) {
        auto vec1 = start_nodes_rand[i];
        std::vector<index_t> vec2;
        for (auto val : vec1) {
          vec2.push_back(pivots[val]);
        }
        start_nodes_rand[i] = vec2;
      }
    }

    // now, perform search over the rest given these results
    {
      SwarmSearch searcher(dataset, &graph);

      // setting the start nodes
      searcher.spawn_threads(num_threads_per_team, num_teams);

      // find the minimum beam width reaching 99% recall
      // printf("k, Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
      for (size_t beam_width : vec_bw) {
        if ((int) beam_width < min_beam_width) continue;

        // initialize the search
        size_t max_tally = num_threads_per_team;
        searcher.set_params(k, beam_width, max_tally);
        searcher.metrics_distance_computations_ = 0;
        searcher.metrics_hops_ = 0;

        // prepare results
        std::vector<std::vector<pair_t>> vec_results(testset_size);
        std::vector<double> vec_latencies(testset_size);

        // search!!
        auto tstart = std::chrono::high_resolution_clock::now();
        for (uint q = 0; q < testset_size; q++) {

          // set the start nodes for this specific query, distributing across threads
          for (size_t j = 0; j < num_threads_per_team; j++) {
            searcher.set_start_nodes(j, start_nodes_rand[j]);
          }

          // prep the results
          std::vector<const data_t*> vq = {queries[q]};
          std::vector<std::vector<pair_t>> vr;
          std::vector<double> vl;

          // do a single search
          if (search_type == "i") {
            searcher.search_independent(vq, vr, vl);
          } else if (search_type == "e") {
            searcher.search_explored(vq, vr, vl);
          } else if (search_type == "b") {
            searcher.search_beam(vq, vr, vl);
          } else if (search_type == "v") {
            searcher.search_visited(vq, vr, vl);
          } else {
            throw std::runtime_error("unknown search option: " + search_type);
          }

          // save the results as they should be
          vec_results[q] = vr[0];
          vec_latencies[q] = vl[0];
        }

        // metrics
        double ave_hops = (double)searcher.metrics_hops_.load() / (double)testset_size;
        double ave_distances = (double)searcher.metrics_distance_computations_.load() / (double)testset_size;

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
        printf("%lu, %lu, %lu, %lu, %lu, %.2f, %.2f, %.4f, %.4f, ", testset_size, num_starts, num_threads_per_team, 0, 0,
                0.0f, 0.0f, 0.0f, 0.0f);
        printf("%lu, %lu, %.2f, %.2f, %.4f, %.4f\n", k, beam_width, ave_hops, ave_distances, ave_lat * 1000, recall);
        break;
        min_beam_width = beam_width - 16;
      }

      // shutdown the threads
      searcher.kill_threads();
    }
  }


  // get the ground truth starting poitns (pivots) within the hierarchy
  const std::vector<std::vector<index_t>> starts_gt = select_gt(pivots, queries, num_starts);

  // MARK: GT
  {
    // now, perform search over the rest given these results
    {
      SwarmSearch searcher(dataset, &graph);
      searcher.spawn_threads(num_threads_per_team, num_teams);

      // find the minimum beam width reaching 99% recall
      // printf("k, Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
      for (size_t beam_width : vec_bw) {
        if ((int) beam_width < min_beam_width) continue;

        // initialize the search
        size_t max_tally = num_threads_per_team;
        searcher.set_params(k, beam_width, max_tally);
        searcher.metrics_distance_computations_ = 0;
        searcher.metrics_hops_ = 0;

        // prepare results
        std::vector<std::vector<pair_t>> vec_results(testset_size);
        std::vector<double> vec_latencies(testset_size);

        // search!!
        auto tstart = std::chrono::high_resolution_clock::now();
        for (uint q = 0; q < testset_size; q++) {

          // set the start nodes for this specific query, distributing across threads
          const auto& query_starts = starts_gt[q];
          if (query_starts.size() != num_starts) throw std::runtime_error("not enough starts!");
          std::vector<std::vector<index_t>> thread_start_nodes(num_threads_per_team, std::vector<index_t>{});
          for (size_t j = 0; j < num_starts; j++) {
            size_t thread_assign = j % num_threads_per_team;
            thread_start_nodes[thread_assign].push_back(query_starts[j]);
          }
          for (size_t j = 0; j < num_threads_per_team; j++) {
            searcher.set_start_nodes(j, thread_start_nodes[j]);
          }

          // prep the results
          std::vector<const data_t*> vq = {queries[q]};
          std::vector<std::vector<pair_t>> vr;
          std::vector<double> vl;

          // do a single search
          if (search_type == "i") {
            searcher.search_independent(vq, vr, vl);
          } else if (search_type == "e") {
            searcher.search_explored(vq, vr, vl);
          } else if (search_type == "b") {
            searcher.search_beam(vq, vr, vl);
          } else if (search_type == "v") {
            searcher.search_visited(vq, vr, vl);
          } else {
            throw std::runtime_error("unknown search option: " + search_type);
          }

          // save the results as they should be
          vec_results[q] = vr[0];
          vec_latencies[q] = vl[0];
        }

        // metrics
        double ave_hops = (double)searcher.metrics_hops_.load() / (double)testset_size;
        double ave_distances = (double)searcher.metrics_distance_computations_.load() / (double)testset_size;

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
        printf("%lu, %lu, %lu, %lu, %lu, %.2f, %.2f, %.4f, %.4f, ", testset_size, num_starts, num_threads_per_team, pivots.size(), 0,
                1.0f, (double) pivots.size(), 10000, 1.0f);
        printf("%lu, %lu, %.2f, %.2f, %.4f, %.4f\n", k, beam_width, ave_hops, ave_distances, ave_lat * 1000, recall);
        break;
        min_beam_width = beam_width - 16;
      }

      // shutdown the threads
      searcher.kill_threads();
    }
  }

  // MARK: SEARCHED
  // printf("Num Queries, k, Threads, #Pivs, Top Beam Width, Top Hops, Top Distances, Top Latency (ms), Top Recall@%u, ", num_starts);
  // printf("Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
  for (auto beam_width_top : vec_beam_width_top) {

    // swarm search on top to get start nodes
    std::vector<std::vector<index_t>> start_nodes_per_query;
    double ave_hops_top;
    double ave_distances_top;
    double ave_latency_top;
    double recall_top;
    {
      SwarmSearch searcher(top_dataset, top_graph);
      searcher.spawn_threads(num_threads_per_team, num_teams);
      size_t max_tally = 0;
      searcher.set_params(num_starts, beam_width_top, max_tally);
      searcher.metrics_distance_computations_ = 0;
      searcher.metrics_hops_ = 0;

      // batch search for the start nodes
      std::vector<std::vector<pair_t>> vec_results(testset_size);
      std::vector<double> vec_latencies(testset_size);

      // perform the search
      searcher.search_independent(queries, vec_results, vec_latencies);

      // get stats
      ave_hops_top = (double)searcher.metrics_hops_.load() / (double)testset_size;
      ave_distances_top = (double)searcher.metrics_distance_computations_.load() / (double)testset_size;
      ave_latency_top = 0;
      for (auto v : vec_latencies) ave_latency_top += v;
      ave_latency_top /= (double) testset_size;

      // convert to the id's within the dataset
      start_nodes_per_query.resize(testset_size);
      for (uint q = 0; q < testset_size; q++) {
        start_nodes_per_query[q].clear();
        for (auto val : vec_results[q]) {
          index_t id = pivots[val.second];
          start_nodes_per_query[q].push_back(id);
        }
      }

      // measure recall of the start nodes
      recall_top = 0;
      for (uint q = 0; q < testset_size; q++) {
        auto gt_vec = starts_gt[q];
        auto est_vec = start_nodes_per_query[q];
        for (index_t rv : gt_vec) {
          if (std::find(est_vec.begin(), est_vec.end(), rv) != est_vec.end()) 
            recall_top += (1.0f);
        }
      }
      recall_top /= (double) (testset_size * num_starts);

      // printf("%lu, %lu, %lu, %lu, %lu, %.2f, %.2f, %.4f, %.4f\n", testset_size, num_starts, num_threads_per_team, pivots.size(), beam_width_top,
      //          ave_hops_top, ave_distances_top, ave_latency_top * 1000, recall_top);

      // shutdown the threads
      searcher.kill_threads();
    }

    // now, perform search over the rest given these results
    {
      SwarmSearch searcher(dataset, &graph);
      searcher.spawn_threads(num_threads_per_team, num_teams);

      // find the minimum beam width reaching 99% recall
      // printf("k, Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
      for (size_t beam_width : vec_bw) {
        if ((int) beam_width < min_beam_width) continue;

        // initialize the search
        size_t max_tally = num_threads_per_team;
        searcher.set_params(k, beam_width, max_tally);
        searcher.metrics_distance_computations_ = 0;
        searcher.metrics_hops_ = 0;

        // prepare results
        std::vector<std::vector<pair_t>> vec_results(testset_size);
        std::vector<double> vec_latencies(testset_size);

        // search!!
        auto tstart = std::chrono::high_resolution_clock::now();
        for (uint q = 0; q < testset_size; q++) {

          // set the start nodes for this specific query, distributing across threads
          const auto& query_starts = start_nodes_per_query[q];
          if (query_starts.size() != num_starts) throw std::runtime_error("not enough starts!");
          std::vector<std::vector<index_t>> thread_start_nodes(num_threads_per_team, std::vector<index_t>{});
          for (size_t j = 0; j < num_starts; j++) {
            size_t thread_assign = j % num_threads_per_team;
            thread_start_nodes[thread_assign].push_back(query_starts[j]);
          }
          for (size_t j = 0; j < num_threads_per_team; j++) {
            searcher.set_start_nodes(j, thread_start_nodes[j]);
          }

          // prep the results
          std::vector<const data_t*> vq = {queries[q]};
          std::vector<std::vector<pair_t>> vr;
          std::vector<double> vl;

          // do a single search
          if (search_type == "i") {
            searcher.search_independent(vq, vr, vl);
          } else if (search_type == "e") {
            searcher.search_explored(vq, vr, vl);
          } else if (search_type == "b") {
            searcher.search_beam(vq, vr, vl);
          } else if (search_type == "v") {
            searcher.search_visited(vq, vr, vl);
          } else {
            throw std::runtime_error("unknown search option: " + search_type);
          }

          // save the results as they should be
          vec_results[q] = vr[0];
          vec_latencies[q] = vl[0];
        }

        // metrics
        double ave_hops = (double)searcher.metrics_hops_.load() / (double)testset_size;
        double ave_distances = (double)searcher.metrics_distance_computations_.load() / (double)testset_size;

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
        printf("%lu, %lu, %lu, %lu, %lu, %.2f, %.2f, %.4f, %.4f, ", testset_size, num_starts, num_threads_per_team, pivots.size(), beam_width_top,
                ave_hops_top, ave_distances_top, ave_latency_top * 1000, recall_top);
        printf("%lu, %lu, %.2f, %.2f, %.4f, %.4f\n", k, beam_width, ave_hops, ave_distances, ave_lat * 1000, recall);
        break;
        min_beam_width = beam_width - 16;
      }

      // shutdown the threads
      searcher.kill_threads();
    }
  }


  delete top_graph;
  delete top_dataset;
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