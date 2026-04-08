/**
 * @file main-termination.cpp
 * @author Cole Foster (cole_foster@brown.edu)
 * @brief 
 * @date 2025-12-18
 * 
 * @copyright Copyright (c) 2025
 * 
*/

// Cole Foster
// Testing the success of swarm search

#include <algorithm>
#include <chrono>
#include <fstream>
#include <vector>
#include <CLI11.hpp>

#include <datasets.hpp>
#include <graphs.hpp>
#include <swarm/swarm-search.hpp>
#include <swarm/start-nodes.hpp>
using namespace swarm;

// func!
template <class EvalRecall>
size_t optimize_V(EvalRecall eval_recall, double target_recall, size_t V, size_t min_V, size_t max_V);

struct Engine {
  datasets::Dataset<float>* dataset;
  SwarmSearch* searcher;

  /* params */
  size_t num_threads_per_team = 1;
  size_t num_teams = 1;
  std::string search_type = "v";
  size_t beam_width = 32;

  /* termination condition */
  size_t max_steps = 0;
  size_t max_tally = 0;

  /* search */
  size_t k = 1;
  size_t num_queries = 1;
  std::vector<std::vector<pair_t>> vec_results;
  std::vector<double> vec_latencies;
  
  /* metrics */
  double ave_distances = 0;
  double ave_hops = 0;
  double ave_latency = 0;
  double throughput = 0;
  double ave_recall = 0;

  void reset() {
    vec_results.clear();
    vec_results.resize(num_queries);
    vec_latencies.clear();
    vec_latencies.resize(num_queries);
    ave_latency = 0;
    throughput = 0;
    ave_recall = 0;
  }
};

void write_vector_tofile(const std::vector<size_t>& v, const std::string& filename);

int main(int argc, char** argv) {
  CLI::App app{"evaluating swarm search"};

  /* dataset options */
  std::string dataset_name = "MSSPACEV1M";
  app.add_option("-D,--dataset_name", dataset_name, "name of the dataset: MSSPACEV1M, MSSPACEV10M");
  std::string dataset_path = "/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";
  app.add_option("-P,--dataset_path", dataset_path, "path to the dataset");
  std::string queries_path = "/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin";
  app.add_option("-Q,--queries_path", queries_path, "path to the queries");
  std::string gt_path = "/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-1M";
  app.add_option("--gt_path", gt_path, "path to the gt");

  /* search options */
  size_t k = 10;
  app.add_option("-k", k, "k for knn");
  std::string graph_name = "VAMANA";
  app.add_option("--gn", graph_name, "path to the graph");
  std::string graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-96-L-256-a-1.2-two_pass-0.graph";
  app.add_option("-G,--graph_path", graph_path, "path to the graph");
  double target_recall = 0.99;
  app.add_option("-a,--recall", target_recall, "target recalls to tune to");

  /* swarm options */
  std::vector<size_t> vec_num_threads_per_team = {1};
  app.add_option("-m,--num_threads", vec_num_threads_per_team, "vec_num_threads_per_team");
  std::vector<size_t> vec_num_teams = {1};
  app.add_option("-t,--num_teams", vec_num_teams, "vector for num_teams");
  std::string search_type = "v";
  // app.add_option("-s", search_type, "i: independent, e: explored, b: beam, v:visited");
  size_t beam_width = 128;
  app.add_option("-b", beam_width, "beam_width"); 
  size_t num_starts = 32;
  app.add_option("--num_starts", num_starts, "num start nodes for each search");

  /* termination option */
  std::string termination_option = "n";
  app.add_option("-o", search_type, "none: none, m: max steps, f: fixed steps, t: tally");
  size_t max_steps = 10000;
  app.add_option("--ms", max_steps, "max_steps"); /* optimizing for */
  size_t max_tally = 0;
  app.add_option("--mt", max_tally, "max_tally");
  CLI11_PARSE(app, argc, argv);

  /* load the dataset, queries, GT, etc from file */
  datasets::Dataset<float> DS;
  DS.load_dataset(datasets::to_DatasetName(dataset_name), dataset_path);
  DS.print_info();
  DS.load_queries(datasets::to_DatasetName(dataset_name), queries_path);
  DS.load_groundtruth(datasets::to_DatasetName(dataset_name), gt_path);
  graphs::Graph G;
  G.load(graph_path, graphs::to_GraphName(graph_name));

  /* convert to swarm objects */
  swarm::DistanceType dt = swarm::DistanceType::L2;
  if (DS.get_distance_type() == datasets::DistanceType::IP) {
    dt = swarm::DistanceType::IP;
  }
  Dataset dataset(DS.get_data_ptr(), DS.get_dataset_size(), DS.get_dimension(), dt);
  dataset.print_info();
  Graph graph(G.get_graph(), G.get_dataset_size(), G.get_max_degree());
  graph.print_info();
  graph.validate();

  /* setup the searcher */
  SwarmSearch searcher(&dataset, &graph);
  {
    printf("Selecting random start nodes: %u\n", num_starts);
    StartNodes start_selector(&graph);
    fflush(stdout);
    /* random start nodes */
    for (uint i = 0; i < swarm::MAX_CORES; i++) {
      auto starts = start_selector.select_random(num_starts, i);
      searcher.set_start_nodes(i, starts);
    }
  }

  /* prep the Engine */
  Engine engine;
  engine.dataset = &DS;
  engine.searcher = &searcher;
  engine.num_queries = DS.get_num_queries();
  engine.search_type = search_type;
  engine.max_tally = max_tally;
  engine.k = k;
  engine.max_steps = max_steps; // optimizing
  engine.beam_width = beam_width;

  // MARK: EVAL
  /* setup the evaluation lambda function */
  auto eval_steps = [&engine](size_t max_steps) {
    std::vector<const float*> queries = engine.dataset->get_queries();
    engine.searcher->set_params(engine.k, engine.beam_width, max_steps, engine.max_tally);
    engine.searcher->metrics_distance_computations_.store(0);
    engine.searcher->metrics_hops_.store(0);

    /* perform the search */
    auto tStart = std::chrono::high_resolution_clock::now();
    engine.searcher->search_visited(queries, engine.vec_results, engine.vec_latencies);
    auto tEnd = std::chrono::high_resolution_clock::now();

    /* record metrics */
    double total_time = std::chrono::duration<double>(tEnd - tStart).count();
    engine.throughput = (double) engine.num_queries / total_time;
    engine.ave_latency = 0;
    for (double val : engine.vec_latencies) engine.ave_latency += val;
    engine.ave_latency /= (double) engine.num_queries;
    engine.ave_recall = engine.dataset->compute_recall(engine.vec_results, engine.k);
    engine.ave_distances = double(engine.searcher->metrics_distance_computations_.load()) / double(engine.num_queries);
    engine.ave_hops = double(engine.searcher->metrics_hops_.load()) / double(engine.num_queries);
    return engine.ave_recall; // returning the recall
  };

  auto eval_beam = [&engine](size_t beam_width) {
    std::vector<const float*> queries = engine.dataset->get_queries();
    engine.searcher->set_params(engine.k, beam_width, engine.max_steps, engine.max_tally);
    engine.searcher->metrics_distance_computations_.store(0);
    engine.searcher->metrics_hops_.store(0);

    /* perform the search */
    auto tStart = std::chrono::high_resolution_clock::now();
    engine.searcher->search_visited(queries, engine.vec_results, engine.vec_latencies);
    auto tEnd = std::chrono::high_resolution_clock::now();

    /* record metrics */
    double total_time = std::chrono::duration<double>(tEnd - tStart).count();
    engine.throughput = (double) engine.num_queries / total_time;
    engine.ave_latency = 0;
    for (double val : engine.vec_latencies) engine.ave_latency += val;
    engine.ave_latency /= (double) engine.num_queries;
    engine.ave_recall = engine.dataset->compute_recall(engine.vec_results, engine.k);
    engine.ave_distances = double(engine.searcher->metrics_distance_computations_.load()) / double(engine.num_queries);
    engine.ave_hops = double(engine.searcher->metrics_hops_.load()) / double(engine.num_queries);
    return engine.ave_recall; // returning the recall
  };


  // MARK: OPT
  /* Optimize for each level of recall */
  printf("Graph: %s\n", graph_path.c_str());
  printf("Dataset, N, D, T, k, threads_per_team, num_teams, num_starts, search_type, termination_option, max_steps, max_tally, target_recall, beam_width, ave_hops, ave_distances, ave latency, throughput, recall\n");
  fflush(stdout);
  
  /* optimize for each pair */
  size_t num_ops = std::min(vec_num_threads_per_team.size(), vec_num_teams.size());
  for (size_t i = 0; i < num_ops; i++) {
    engine.num_threads_per_team = vec_num_threads_per_team[i];
    engine.num_teams = vec_num_teams[i];
    searcher.spawn_threads(engine.num_threads_per_team, engine.num_teams); 
    searcher.remove_no_query();

    /* perform optimization to hit the desired recall threshold */
    // if (termination_option == "n") {
    //   beam_width = optimize_V(eval_beam, target_recall, beam_width, 1, 1024); // optimizing beam width
    // } else {
    //   max_steps = optimize_V(eval_steps, target_recall, max_steps, 1, 1024); // optimizing 
    // }

    /* eval and output stats */
    searcher.setup_per_query_dist(engine.num_queries, engine.num_threads_per_team);
    if (termination_option == "n") {
      eval_beam(beam_width);
    } else {
      eval_steps(max_steps);
    }

    /* print the stats */
    printf("%s, %lu, %lu, ", dataset_name.c_str(), dataset.get_dataset_size(), dataset.get_dimension());
    printf("%lu, %lu, %lu, %lu, %lu, %s, %s, %lu, %lu, ", engine.num_queries, k, engine.num_threads_per_team, engine.num_teams, num_starts, search_type.c_str(), termination_option.c_str(), max_steps, max_tally);
    printf("%.3f, %lu, %.2f, %.2f, %.4f, %.2f, %.4f\n", target_recall, beam_width, engine.ave_hops, engine.ave_distances, engine.ave_latency, engine.throughput, engine.ave_recall);
    fflush(stdout);
    searcher.kill_threads();

    /* the step now is to save / process the thing */
    /*
      We want to average the histograms among queries
      So, for m workers per query, we will sort by the value (distances, hops) per query and average along that
      Then, we will get the distribution across the number of threads
    */
  //   std::vector<double> distrib_hops(engine.num_threads_per_team, 0);
  //   for (size_t q = 0; q < engine.num_queries; q++) {
  //     std::sort(searcher.metrics_per_query_hops_[q].begin(), searcher.metrics_per_query_hops_[q].end());
  //     for (size_t j = 0; j < searcher.metrics_per_query_hops_[q].size(); j++) {
  //       distrib_hops[j] += searcher.metrics_per_query_hops_[q][j];
  //     }
  //   }
  //   printf("hops distribution:");
  //   for (size_t j = 0; j < engine.num_threads_per_team; j++) {
  //     distrib_hops[j] /= (double) engine.num_queries;
  //     printf("%.2f,", distrib_hops[j]);
  //   }
  //   printf("\n");

  //   std::vector<double> distrib_dists(engine.num_threads_per_team, 0);
  //   for (size_t q = 0; q < engine.num_queries; q++) {
  //     std::sort(searcher.metrics_per_query_distances_[q].begin(), searcher.metrics_per_query_distances_[q].end());
  //     for (size_t j = 0; j < searcher.metrics_per_query_distances_[q].size(); j++) {
  //       distrib_dists[j] += searcher.metrics_per_query_distances_[q][j];
  //     }
  //   }
  //   printf("dists distribution:");
  //   for (size_t j = 0; j < engine.num_threads_per_team; j++) {
  //     distrib_dists[j] /= (double) engine.num_queries;
  //     printf("%.2f,", distrib_dists[j]);
  //   }
  //   printf("\n");

    /* printing out for 10 queries */
    // srand(9);
    // std::vector<index_t> qpick{};
    // for (size_t qid = 0; qid < 10; qid++) {
    //   index_t q = (index_t) (rand() % engine.num_queries);
    //   qpick.push_back(q);
    // }

    // /* printing out hops */ 
    // for (size_t qid = 0; qid < 10; qid++) {
    //   index_t q = qpick[qid];
    //   printf("%lu->%u, ", qid, q);

    //   /* print out the hops */
    //   auto vec = searcher.metrics_per_query_hops_[q];
    //   std::sort(vec.begin(), vec.end());
    //   for (auto v : vec) {
    //     printf("%lu,", v);
    //   }
    //   printf("\n");
    // }

    // /* printing out distnaces */ 
    // for (size_t qid = 0; qid < 10; qid++) {
    //   index_t q = qpick[qid];
    //   printf("%lu->%u, ", qid, q);

    //   /* print out the hops */
    //   auto vec = searcher.metrics_per_query_distances_[q];
    //   std::sort(vec.begin(), vec.end());
    //   for (auto v : vec) {
    //     printf("%lu,", v);
    //   }
    //   printf("\n");
    // }

    {    
      // for 1k queries 
      size_t nq = 1000;
      srand(9);
      std::vector<index_t> qpick{};
      for (size_t qid = 0; qid < nq; qid++) {
        index_t q = (index_t) (rand() % engine.num_queries);
        qpick.push_back(q);
      }

      // gather hops
      std::vector<size_t> thops;
      for (size_t qid = 0; qid < nq; qid++) {
        index_t q = qpick[qid];
        thops.push_back(searcher.metrics_per_query_hops_[q][0]);
      }
      std::sort(thops.begin(), thops.end());
      write_vector_tofile(thops, std::string("tmp-hops-b-") + std::to_string(beam_width) + ".txt");

      // gather distances
      std::vector<size_t> tdist;
      for (size_t qid = 0; qid < nq; qid++) {
        index_t q = qpick[qid];
        tdist.push_back(searcher.metrics_per_query_distances_[q][0]);
      }
      std::sort(tdist.begin(), tdist.end());
      write_vector_tofile(tdist, std::string("tmp-dists-b-") + std::to_string(beam_width) + ".txt");
    }
  }

  return 0;
}








/* binary search, written with GPT-5 */
template <class EvalRecall>
size_t optimize_V(EvalRecall eval_recall, double target_recall, size_t V, size_t min_V, size_t max_V) {
  V = std::clamp(V, min_V, max_V);

  /* Helper lambda function: binary search within [lo, hi] */
  auto binary_search = [&](size_t lo, size_t hi) -> size_t {
    if (eval_recall(lo) >= target_recall) return lo;
    while (hi - lo > 1) {
      int mid = lo + (hi - lo) / 2;
      if (eval_recall(mid) >= target_recall) {
        hi = mid;  // can still meet target, try smaller
      } else {
        lo = mid;  // too small, move up
      }
    }
    return hi;  // hi is the smallest that works
  };

  // Case 1: starting size already good → decrease beam width
  double r = eval_recall(V);
  size_t best_V;
  if (r >= target_recall) {
    size_t hi = V;
    size_t lo = std::max(min_V, hi / 2);

    // Exponential search downward to find lower bound
    r = eval_recall(lo);
    while (lo > min_V && r >= target_recall) {
      hi = lo;
      lo = std::max(min_V, lo / 2);
      r = eval_recall(lo);
    }

    // Now [lo, hi] brackets the solution (or lo == min_V)
    // If even min_beam works, that’s the answer.
    if (lo == min_V && r >= target_recall) {
      return min_V;
    }

    /* binary search */
    best_V = binary_search(lo, hi);
  }
  // Case 2: starting beam not good enough → increase beam width
  else {
    size_t lo = V;
    size_t hi = std::min(max_V, std::max(V * 2, V + 1));

    // Exponential search upward to find upper bound
    r = eval_recall(hi);
    while (hi <= max_V && r < target_recall) {
      lo = hi;
      if (hi == max_V) break;
      hi = std::min(max_V, hi * 2);
      r = eval_recall(hi);
    }

    // If even max_V doesn't reach target, fail.
    if (hi == max_V && r < target_recall) {
      return max_V;
    }

    /* binary search */
    best_V = binary_search(lo, hi);
  }

  return best_V;
}


void write_vector_tofile(const std::vector<size_t>& v, const std::string& filename) {
  std::ofstream out(filename);
  if (!out) return;  // or throw
  for (size_t x : v) {
      out << x << '\n';
  }
}