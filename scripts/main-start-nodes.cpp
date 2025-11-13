// Cole Foster
// Testing the success of swarm search

#include <CLI11.hpp>
#include <algorithm>
#include <random>
#include <chrono>
#include <fstream>
#include <swarm/eval.hpp>
#include <swarm/swarm-search.hpp>
#include <vector>


#include <omp.h>

using namespace swarm;

// dataset params
Dataset* dataset;

// start node selectors
std::vector<index_t> select_random(size_t num_starts, size_t seed = 3);
std::vector<std::vector<index_t>> select_hierarchy(size_t num_starts, size_t num_pivots, std::vector<const data_t*> queries, size_t seed = 7);

int main(int argc, char** argv) {
  CLI::App app{"testing impact of start nodes"};
  argv = app.ensure_utf8(argv);

  // dataset / graph input
  DatasetName dataset_name = DatasetName::MSSPACEV1M;
  std::string dataset_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";
  std::string queries_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/query.i8bin";
  std::string gt_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/msspacev-gt-1M";
  std::string graph_path = "/users/cfoste18/scratch/ICDE/graph-MSSPACEV1M-d-64.bin";

  // test parameters
  std::vector<size_t> vec_num_threads_per_team = {1, 2, 4, 8, 16, 32};
  app.add_option("--vec_p", vec_num_threads_per_team, "vec_num_threads_per_team");
  std::vector<size_t> vec_beam_width = {104, 44, 20, 10, 4, 2};
  app.add_option("--vec_b", vec_beam_width, "vec_beam_width");
  size_t num_pivots = 32;
  app.add_option("--num_pivots", num_pivots, "num_pivots, 32 for random");
  size_t num_teams = 1;
  std::string search_type = "v";
  size_t k = 1;
  CLI11_PARSE(app, argc, argv);

  const size_t num_starts = 32;
  size_t num_tests = std::min(vec_num_threads_per_team.size(), vec_beam_width.size());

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
  size_t testset_size = eval.get_num_queries();

  // load the gt
  eval.load_groundtruth(gt_path);

  // okay, now perform the search
  // printf("Searching with random start nodes...\n");
  // {
  //   SwarmSearch searcher(dataset, &graph);
  //   std::vector<index_t> start_nodes_random = select_random(num_starts);

  //   printf("Num Queries, k, Threads, Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
  //   for (size_t i = 0; i < num_tests; i++) {
  //     size_t num_threads_per_team = vec_num_threads_per_team[i];
  //     size_t beam_width = vec_beam_width[i];

  //     // distribute the start nodes across the searches
  //     std::vector<std::vector<index_t>> thread_start_nodes(num_threads_per_team, std::vector<index_t>{});
  //     for (size_t j = 0; j < num_starts; j++) {
  //       size_t thread_assign = j % num_threads_per_team;
  //       thread_start_nodes[thread_assign].push_back(start_nodes_random[j]);
  //     }
  //     for (size_t j = 0; j < num_threads_per_team; j++) {
  //       searcher.set_start_nodes(j, thread_start_nodes[j]);
  //     }

  //     // initialize threads
  //     searcher.spawn_threads(num_threads_per_team, num_teams);

  //     // initialize the search
  //     size_t max_tally = num_threads_per_team;
  //     searcher.set_params(k, beam_width, max_tally);
  //     searcher.metrics_distance_computations_ = 0;
  //     searcher.metrics_hops_ = 0;

  //     // prepare results
  //     std::vector<std::vector<pair_t>> vec_results(testset_size);
  //     std::vector<double> vec_latencies(testset_size);

  //     // search!!
  //     auto tstart = std::chrono::high_resolution_clock::now();
  //     if (search_type == "i") {
  //       searcher.search_independent(queries, vec_results, vec_latencies);
  //     } else if (search_type == "e") {
  //       searcher.search_explored(queries, vec_results, vec_latencies);
  //     } else if (search_type == "b") {
  //       searcher.search_beam(queries, vec_results, vec_latencies);
  //     } else if (search_type == "v") {
  //       searcher.search_visited(queries, vec_results, vec_latencies);
  //     } else {
  //       throw std::runtime_error("unknown search option: " + search_type);
  //     }
  //     auto tend = std::chrono::high_resolution_clock::now();
  //     double total_time = std::chrono::duration_cast<std::chrono::duration<double>>(tend - tstart).count();
  //     double throughput = (double)testset_size / total_time;

  //     double ave_hops = (double)searcher.metrics_hops_.load() / (double)testset_size;
  //     double ave_distances = (double)searcher.metrics_distance_computations_.load() / (double)testset_size;

  //     // measure ave latency
  //     double ave_lat = 0;
  //     for (size_t q = 0; q < testset_size; q++) {
  //       ave_lat += vec_latencies[q];
  //     }
  //     ave_lat /= (double)testset_size;

  //     // measure recall@k
  //     double recall = eval.measure_recall_duplicates_slow(vec_results, k);

  //     // report results
  //     // printf("Num Queries, k, Threads, Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
  //     printf("%lu, %lu, %lu, %lu, %.2f, %.2f, %.4f, %.4f\n", testset_size, k, num_threads_per_team, beam_width,
  //            ave_hops, ave_distances, ave_lat * 1000, recall);

  //     // shutdown the threads
  //     searcher.kill_threads();
  //   }
  // }

  // okay, now perform the search
  printf("Searching with start nodes from a hierarchy...\n");
  {
    SwarmSearch searcher(dataset, &graph);

    if (num_pivots < num_starts) throw std::runtime_error("need more pivots");
    printf(" * selecting start nodes from num_pivots=%lu\n", num_pivots);
    std::vector<std::vector<index_t>> start_nodes_per_query = select_hierarchy(num_starts, num_pivots, queries);

    // perform the loop
    printf("Num Queries, k, Threads, Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
    for (size_t i = 0; i < num_tests; i++) {
      size_t num_threads_per_team = vec_num_threads_per_team[i];
      size_t beam_width = vec_beam_width[i];

      // initialize threads
      searcher.spawn_threads(num_threads_per_team, num_teams);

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

      // report results
      // printf("Num Queries, k, Threads, Beam Width, Hops, Distances, Latency (ms), Recall@%lu\n", k);
      printf("%lu, %lu, %lu, %lu, %.2f, %.2f, %.4f, %.4f\n", testset_size, k, num_threads_per_team, beam_width,
             ave_hops, ave_distances, ave_lat * 1000, recall);

      // shutdown the threads
      searcher.kill_threads();
    }
  }

  delete dataset;
  return 0;
}



// selecting random start nodes
std::vector<index_t> select_random(size_t num_starts, size_t seed) {
  std::vector<index_t> nodes;

  size_t dataset_size = dataset->get_dataset_size();
  srand(seed);
  for (size_t i = 0; i < num_starts; i++) {
    nodes.push_back(rand() % dataset_size);
  }
  return nodes;
}

// select a random set of start nodes
std::vector<std::vector<index_t>> select_hierarchy(size_t num_starts, size_t num_pivots, std::vector<const data_t*> queries, size_t seed) {
  std::vector<std::vector<index_t>> start_nodes_per_query;

  // randomly sample nodes to form the hierarchy
  std::vector<index_t> pivots;
  {
    std::vector<index_t> all_indices(dataset->get_dataset_size()); // N
    std::iota(all_indices.begin(), all_indices.end(), 0); // 0 to N-1
    std::shuffle(all_indices.begin(), all_indices.end(), std::default_random_engine(seed));
    pivots.insert(pivots.begin(), all_indices.begin(), all_indices.begin() + num_pivots);
  }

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




