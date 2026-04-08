/**
 * @file main-swarm-two-stage.cpp
 * @author Cole Foster (cole_foster@brown.edu)
 * @brief 
 * @date 2026-01-15
 * 
 * @copyright Copyright (c) 2026
 * 
*/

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
  SwarmSearchParams* SP;
  size_t num_threads_per_team = 1;
  size_t num_teams = 1;

  Engine(datasets::Dataset<float>* ds, SwarmSearch* alg) {
    dataset = ds;
    searcher = alg;
    SP = &searcher->SP_;
  }

  /* search */
  size_t k = 1;
  size_t num_queries = 1;
  std::vector<std::vector<pair_t>> vec_results;
  std::vector<double> vec_latencies;
  
  /* metrics */
  double ave_distances = 0;
  double ave_hops = 0;
  double ave_distances_top = 0;
  double ave_hops_top = 0;
  double ave_latency = 0;
  double throughput = 0;
  double ave_recall = 0;

  void reset() {
    vec_results.clear();
    vec_results.resize(num_queries);
    vec_latencies.clear();
    vec_latencies.resize(num_queries);
    ave_distances = 0;
    ave_hops = 0;
    ave_distances_top = 0;
    ave_hops_top = 0;
    ave_latency = 0;
    throughput = 0;
    ave_recall = 0;
  }
};



// MARK: ARGS
int main(int argc, char** argv) {
  printf("Begin two-stage swarm search...\n");
  CLI::App app{"Swarm search, oracle starts"};

  /* dataset options */
  std::string dataset_name = "MSSPACEV1M";
  app.add_option("-D,--dataset_name", dataset_name, "name of the dataset: MSSPACEV1M, MSSPACEV10M");
  std::string dataset_path = "/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";
  app.add_option("-P,--dataset_path", dataset_path, "path to the dataset");
  std::string queries_path = "/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin";
  app.add_option("-Q,--queries_path", queries_path, "path to the queries");
  std::string gt_path = "/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-1M";
  app.add_option("--gt_path", gt_path, "path to the gt");
  size_t num_queries = 0;
  app.add_option("-T", num_queries, "num_queries, 0 gives all");

  /* search options */
  size_t k = 10;
  app.add_option("-k", k, "k for knn");
  std::string graph_name = "VAMANA";
  app.add_option("--gn", graph_name, "path to the graph");
  std::string graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-96-L-256-a-1.2-two_pass-0.graph";
  app.add_option("-G,--graph_path", graph_path, "path to the graph");
  double target_recall = 0; // 0.99;
  app.add_option("-a,--recall", target_recall, "target recall. Value greater than 0 invokes tuning beam width");

  /* swarm options */
  size_t num_threads_per_team = 1;
  app.add_option("-m,--num_threads", num_threads_per_team, "num_threads_per_team");
  size_t num_teams = 1;
  app.add_option("-t,--num_teams", num_teams, "num_teams");
  std::vector<size_t> vec_beam_width = {4};
  app.add_option("-b", vec_beam_width, "starting beam_width. Not mean to be used with tuning, -a flag");
  size_t subset_size = 1;
  app.add_option("-S", subset_size, "num starts");

  /* search options */
  int type_starts = -1;    // -1: default, 0: no redistribution, 1: redistribute all nodes evenly, 2: redistribute closest nodes
  app.add_option("--ts", type_starts, "type_starts (redistribution policy)");
  int type_list = -1;    // -1: default, 0: visited list, 1: beam list, 2: explored list, 3: independent
  app.add_option("--tl", type_list, "type_list (list type)");
  int type_edges = -1;     // -1: default, 0: closest, 1: furthest, 2: random
  app.add_option("--te", type_edges, "type_search (list type)");
  bool search_bottom = true;     // if false, skip the search over graph (to test quality of start nodes )
  app.add_option("--search_bottom", search_bottom, "search_bottom ? ");
  bool search_top = true;        // if false, skip the initial top search (to test search quality without it)
  app.add_option("--search_top", search_top, "search_top ? ");

  /* first stage options */
  size_t num_threads_top = 0;
  app.add_option("--mt", num_threads_top, "num_threads_top 0 is all of them");
  std::vector<size_t> vec_beam_width_top = {};
  app.add_option("--bt", vec_beam_width_top, "vec_beam_width_top");
  std::vector<size_t> vec_max_neighbors_top = {32};
  app.add_option("--dt", vec_max_neighbors_top, "vec_max_neighbors_top");
  // size_t vec_max_steps_top {10000};
  // app.add_option("--mst", vec_max_steps_top, "vec_max_steps_top");

  CLI11_PARSE(app, argc, argv);

  printf("Given the Command Line Arguments:\n");
  printf(" * dataset_name=%s\n", dataset_name.c_str());
  printf(" * dataset_path=%s\n", dataset_path.c_str());
  printf(" * queries_path=%s\n", queries_path.c_str());
  printf(" * gt_path=%s\n", gt_path.c_str());
  printf(" * T=%lu\n", num_queries);

  printf(" * k=%lu\n", k);
  printf(" * graph_name=%s\n", graph_name.c_str());
  printf(" * graph_path=%s\n", graph_path.c_str());
  printf(" * target_recall=%.3f\n", target_recall);

  printf(" * num_threads_per_team=%lu\n", num_threads_per_team);
  printf(" * num_teams=%lu\n", num_teams);
  printf(" * vec_beam_width=");
  for (auto v : vec_beam_width) printf("%lu,",v);
  printf("\n");
  printf(" * subset_size=%lu\n", subset_size);

  printf(" * type_starts=%d\n", type_starts);
  printf(" * type_list=%d\n", type_list);
  printf(" * type_edges=%d\n", type_edges);
  printf(" * search_top=%d\n", search_top);
  printf(" * search_bottom=%d\n", search_bottom);

  printf(" * num_threads_top=%lu\n", num_threads_top);
  printf(" * vec_beam_width_top=");
  for (auto v : vec_beam_width_top) printf("%lu,",v);
  printf("\n");
  printf(" * vec_max_neighbors_top=");
  for (auto v : vec_max_neighbors_top) printf("%lu,",v);
  printf("\n");
  fflush(stdout);

  // MARK: LOAD
  printf("Loading dataset...\n");
  datasets::Dataset<float> DS;
  DS.load_dataset(datasets::to_DatasetName(dataset_name), dataset_path);
  DS.print_info();
  DS.load_queries(datasets::to_DatasetName(dataset_name), queries_path);
  DS.load_groundtruth(datasets::to_DatasetName(dataset_name), gt_path);

  printf("Loading graph...\n");
  graphs::Graph G;
  G.load(graph_path, graphs::to_GraphName(graph_name));

  // MARK: SWARM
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
  printf("Setup searcher...\n");
  SwarmSearch searcher(&dataset, &graph);

  /* prep the ewngine */
  Engine engine(&DS, &searcher);
  engine.num_queries = DS.get_num_queries();
  if (num_queries > 0 && num_queries < engine.num_queries) {
    engine.num_queries = num_queries;
  }
  engine.k = k;
  engine.num_threads_per_team = num_threads_per_team;
  engine.num_teams = num_teams;

  /* prep the search-time parameters */
  engine.SP->k = k;
  engine.SP->beam_width = 4;     // init, varied by vec or optimization
  engine.SP->k_top = std::max(k,num_threads_per_team);          // k_top=k
  if (type_starts >= 0) {
    engine.SP->type_starts = type_starts;
  }
  if (type_list >= 0) {
    engine.SP->type_list = type_list;
  }
  if (type_edges >= 0) {
    engine.SP->type_edges = type_edges;
  }
  engine.SP->num_threads_top = num_threads_top;
  engine.SP->search_top = search_top;
  engine.SP->search_bottom = search_bottom;

  // MARK: STARTS
  {
    subset_size = std::max(subset_size, num_threads_per_team);
    subset_size = std::min(subset_size, DS.get_dataset_size());

    /* shuffle indices in a random order */
    std::vector<index_t> indices(DS.get_dataset_size());
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rand_engine(5); // random shuffle of the dataset
    std::shuffle(indices.begin(), indices.end(), rand_engine);
    indices.resize(subset_size);

    /* assign the subset elements to different workers, cycling through them */
    size_t num_groups = num_threads_per_team;
    std::vector<std::vector<index_t>> vec_start_nodes(num_groups);
    size_t group_id = 0;
    for (index_t element : indices) {
      if (group_id >= num_groups) group_id = 0;
      vec_start_nodes[group_id].push_back(element);
      group_id++;
    }

    /* assign as start nodes to the searcher */
    for (size_t i = 0; i < num_groups; i++) {
      searcher.set_start_nodes(i, vec_start_nodes[i]);
    }
  }

  // MARK: EVAL
  /* setup the evaluation lambda function */
  auto eval_recall = [&engine](size_t beam_width) {
    engine.reset();
    engine.SP->beam_width = beam_width;

    /* prep the queries */
    std::vector<const float*> queries = engine.dataset->get_queries();
    queries.resize(engine.num_queries);

    /* prep the stats */
    engine.searcher->metrics_distance_computations_.store(0);
    engine.searcher->metrics_hops_.store(0);
    engine.searcher->metrics_distance_computations_top_.store(0);
    engine.searcher->metrics_hops_top_.store(0);

    /* perform the search */
    auto tStart = std::chrono::high_resolution_clock::now();
    engine.searcher->search_two_stage(queries, engine.vec_results, engine.vec_latencies);
    auto tEnd = std::chrono::high_resolution_clock::now();

    /* record metrics */
    double total_time = std::chrono::duration<double>(tEnd - tStart).count();
    engine.throughput = (double) engine.num_queries / total_time;
    engine.ave_latency = 0;
    for (double val : engine.vec_latencies) engine.ave_latency += val;
    engine.ave_latency /= (double) engine.num_queries;
    engine.ave_recall = engine.dataset->compute_recall(engine.vec_results, engine.k);
    engine.ave_hops = double(engine.searcher->metrics_hops_.load()) / double(engine.num_queries);
    engine.ave_distances = double(engine.searcher->metrics_distance_computations_.load()) / double(engine.num_queries);
    engine.ave_hops_top = double(engine.searcher->metrics_hops_top_.load()) / double(engine.num_queries);
    engine.ave_distances_top = double(engine.searcher->metrics_distance_computations_top_.load()) / double(engine.num_queries);
    return engine.ave_recall; // returning recall
  };


  
  // MARK: OPT TOP
  /* setup the evaluation lambda function */
  auto opt_recall_top = [&engine, &eval_recall](double target_recall, size_t min_val, size_t max_val, size_t& best_b, size_t& best_b_top) {
    best_b = 0;
    best_b_top = 0;
    double best_dist = (double) engine.dataset->get_dataset_size();

    /* grid search optimization over the range */
    for (size_t i = min_val; i < max_val; i++) {
      size_t beam_width_top = i; 
      engine.SP->beam_width_top = beam_width_top;

      /* opt over the beam width for this given top beam width */
      size_t beam_width = 1;
      beam_width = optimize_V(eval_recall, target_recall, beam_width, 1, 1024);

      /* eval now */
      eval_recall(beam_width);

      /* store the distances required */
      double dist = engine.ave_distances;
      // printf(" (%u + %u --> %.2f)\n", beam_width_top, beam_width, dist);
      // fflush(stdout);
      if (dist < best_dist) {
        best_dist = dist;
        best_b = beam_width;
        best_b_top = beam_width_top;
      } else if (dist > 1.5*best_dist) {
        break;
      }
    }
  
    return;
  };

  // MARK: RUN
  printf("Two-Stage Swarm Search\n");
  printf("Graph: %s\n", graph_path.c_str());
  printf("Type Starts: %d\n", engine.SP->type_starts);
  printf("Type List: %d\n", engine.SP->type_list);
  printf("Type Edges: %d\n", engine.SP->type_edges);
  printf("num_threads_top: %lu\n", num_threads_top);
  printf("Dataset, N, D, T, k, threads_per_team, num_teams, subset_size, degree_top, beam_top, target_recall, beam_width, ave_hops_top, ave_dists_top, ave_hops, ave_distances, ave latency, throughput, recall\n");
  fflush(stdout);
  for (size_t max_neighbors_top : vec_max_neighbors_top) {
    engine.SP->max_neighbors_top = max_neighbors_top;

    if (vec_beam_width_top.size() == 0) {
      if (target_recall <= 0) throw std::runtime_error("need recall to opt for");
      engine.num_threads_per_team = num_threads_per_team;
      engine.num_teams = num_teams;
      searcher.spawn_threads(engine.num_threads_per_team, engine.num_teams); 

      /* optimize to find the best  width */
      engine.num_queries = 1000; 
      size_t beam_width, beam_width_top;
      opt_recall_top(target_recall, 1, 128, beam_width, beam_width_top);
      engine.SP->beam_width_top = beam_width_top;

      /* eval and output stats */
      engine.num_queries = DS.get_num_queries();
      eval_recall(beam_width);

      /* print the stats */
      printf("%s, %lu, %lu, ", dataset_name.c_str(), dataset.get_dataset_size(), dataset.get_dimension());
      printf("%lu, %lu, %lu, %lu, %lu, %lu, %lu, ", engine.num_queries, k, engine.num_threads_per_team, engine.num_teams, subset_size, max_neighbors_top, beam_width_top);
      printf("%.3f, %lu, %.2f, %.2f, %.2f, %.2f, %.4f, %.2f, %.4f\n", target_recall, beam_width, engine.ave_hops_top, engine.ave_distances_top, engine.ave_hops, engine.ave_distances, engine.ave_latency, engine.throughput, engine.ave_recall);
      fflush(stdout);
      searcher.kill_threads();

    } else {

      for (size_t beam_width_top : vec_beam_width_top) {
        engine.SP->beam_width_top = beam_width_top;

        for (size_t beam_width : vec_beam_width) {
          engine.num_threads_per_team = num_threads_per_team;
          engine.num_teams = num_teams;
          searcher.spawn_threads(engine.num_threads_per_team, engine.num_teams); 

          /* perform optimization to hit the desired recall threshold */
          if (target_recall > 0) {
            beam_width = optimize_V(eval_recall, target_recall, beam_width, 1, 2048);
          }

          /* eval and output stats */
          eval_recall(beam_width);

          /* print the stats */
          printf("%s, %lu, %lu, ", dataset_name.c_str(), dataset.get_dataset_size(), dataset.get_dimension());
          printf("%lu, %lu, %lu, %lu, %lu, %lu, %lu, ", engine.num_queries, k, engine.num_threads_per_team, engine.num_teams, subset_size, max_neighbors_top, beam_width_top);
          printf("%.3f, %lu, %.2f, %.2f, %.2f, %.2f, %.4f, %.2f, %.4f\n", target_recall, beam_width, engine.ave_hops_top, engine.ave_distances_top, engine.ave_hops, engine.ave_distances, engine.ave_latency, engine.throughput, engine.ave_recall);
          fflush(stdout);
          searcher.kill_threads();
        }
      }
    }
  }
  

  return 0;
}

// MARK: OPT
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