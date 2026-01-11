// Cole Foster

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
  bool flag_top = false;
  bool flag_disjoint = false;

  /* params */
  size_t num_threads_per_team = 1;
  size_t num_teams = 1;
  size_t max_steps = 10000;
  size_t max_tally = 0;

  /* params: top */
  bool search_bottom_ = true;     // search on bottom (turn off to measure recall of start nodes )
  bool search_top_ = true;        // swarm search for start nodes 
  bool search_top_join_ = true;   // join results of starts, distributing best nodes 
  size_t k_top_ = 1;              // k_top_
  size_t beam_width_top_ = 1;     // beam width on top, b_bar
  size_t max_neighbors_top_ = 32; // max neighbors to consider on top, d_bar
  int search_top_type = 0;        // type of neighbor-limiting, 0: closest, 1: furthest, 2: random
  size_t max_steps_top_ = 1000;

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
    ave_latency = 0;
    throughput = 0;
    ave_recall = 0;
  }
};

int main(int argc, char** argv) {
  printf("START!... ...\n");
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

  /* search options */
  size_t k = 10;
  app.add_option("-k", k, "k for knn");
  std::string graph_name = "VAMANA";
  app.add_option("--gn", graph_name, "path to the graph");
  std::string graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-96-L-256-a-1.2-two_pass-0.graph";
  app.add_option("-G,--graph_path", graph_path, "path to the graph");
  double target_recall = 0.99; 
  app.add_option("-a,--recall", target_recall, "target recall");
  size_t num_queries = 0; 
  app.add_option("-T", num_queries, "num_queries");

  /* swarm options */
  size_t num_threads_per_team = 1;
  app.add_option("-m,--num_threads", num_threads_per_team, "num_threads_per_team");
  size_t num_teams = 1;
  app.add_option("-t,--num_teams", num_teams, "num_teams");
  size_t max_tally = 0;
  app.add_option("--mt", max_tally, "max_tally");
  size_t beam_width = 4;
  app.add_option("-b", beam_width, "starting beam_width");

  /* top graph options */
  size_t num_starts = 32;
  app.add_option("-S", num_starts, "num starts");
  bool search_bottom = true;
  app.add_option("--sb", search_bottom, "search_bottom 0/1");
  bool search_top = true;
  app.add_option("--st", search_top, "search_top 0/1");
  bool search_top_join = true;
  app.add_option("--stj", search_top_join, "search_top_join 0/1");
  std::vector<size_t> vec_beam_width_top = {1};
  app.add_option("--bt", vec_beam_width_top, "vec_beam_width_top");
  std::vector<size_t> vec_max_neighbors_top = {32};
  app.add_option("--dt", vec_max_neighbors_top, "vec_max_neighbors_top");
  int search_top_type = 0;
  app.add_option("--stt", search_top_type, "search_top_type 0/1/2");
  CLI11_PARSE(app, argc, argv);

  printf("Given the Parameters:\n");
  printf(" * dataset_name=%s\n", dataset_name.c_str());
  printf(" * dataset_path=%s\n", dataset_path.c_str());
  printf(" * queries_path=%s\n", queries_path.c_str());
  printf(" * gt_path=%s\n", gt_path.c_str());

  printf(" * k=%lu\n", k);
  printf(" * graph_name=%s\n", graph_name.c_str());
  printf(" * graph_path=%s\n", graph_path.c_str());
  printf(" * target_recall=%.3f\n", target_recall);

  printf(" * num_threads_per_team=%lu\n", num_threads_per_team);
  printf(" * num_teams=%lu\n", num_teams);
  printf(" * beam_width=%lu\n", beam_width);


  printf(" * num_starts=%lu\n", num_starts);
  printf(" * search_bottom=%u\n", search_bottom);
  printf(" * search_top=%u\n", search_top);
  printf(" * search_top_join=%u\n", search_top_join);
  printf(" * vec_beam_width_top size=%lu\n", vec_beam_width_top.size());
  printf(" * vec_max_neighbors_top size=%lu\n", vec_max_neighbors_top.size());
  printf(" * search_top_type=%d\n", search_top_type);
  fflush(stdout);

  /* load the dataset, queries, GT, etc from file */
  printf("Loading dataset...\n");
  fflush(stdout);
  datasets::Dataset<float> DS;
  DS.load_dataset(datasets::to_DatasetName(dataset_name), dataset_path);
  DS.print_info();
  DS.load_queries(datasets::to_DatasetName(dataset_name), queries_path);
  DS.load_groundtruth(datasets::to_DatasetName(dataset_name), gt_path);

  printf("Loading bottom graph...\n");
  fflush(stdout);
  graphs::Graph G;
  G.load(graph_path, graphs::to_GraphName(graph_name));

  // MARK: SWARM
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

  // MARK: TODO
  /* validate graph is ordered by increasing distance */

  /* setup the searcher */
  printf("Setup searcher...\n");
  SwarmSearch searcher(&dataset, &graph);

  /* prep the Engine */
  Engine engine;
  engine.dataset = &DS;
  engine.searcher = &searcher;
  engine.num_queries = DS.get_num_queries();
  if (num_queries < engine.num_queries) engine.num_queries = num_queries;
  engine.max_tally = max_tally;
  engine.k = k;
  engine.num_threads_per_team = num_threads_per_team;
  engine.num_teams = num_teams;

  /* SET TOP PARAMS */
  engine.search_bottom_ = search_bottom; 
  engine.search_top_ = search_top;      
  engine.search_top_join_ = search_top_join;  
  engine.k_top_ = num_threads_per_team;
  // engine.beam_width_top_ = beam_width_top;    
  // engine.max_neighbors_top_ = max_neighbors_top; 
  engine.search_top_type = search_top_type;        
 

  // MARK: STARTS
  /* setup the start nodes */
  {
    /* shuffle the elements into a random order */
    std::vector<index_t> indices(DS.get_dataset_size());
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rand_engine(5); // random shuffle of the dataset
    std::shuffle(indices.begin(), indices.end(), rand_engine);
    size_t num_groups = num_threads_per_team;
    if (num_groups * num_starts < indices.size()) {
      indices.resize(num_groups * num_starts);
    }

    /* assign the subset elements to different workers, cycling through them */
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
    std::vector<const float*> queries = engine.dataset->get_queries();
    queries.resize(engine.num_queries);
    
    // bottom search params (normal)
    engine.searcher->set_params(engine.k, beam_width, engine.max_steps, engine.max_tally);

    // top search params
    engine.searcher->search_bottom_= engine.search_bottom_;  
    engine.searcher->search_top_ = engine.search_top_;  
    engine.searcher->search_top_join_ = engine.search_top_join_;
    engine.searcher->k_top_ = engine.k_top_;
    engine.searcher->beam_width_top_ = engine.beam_width_top_; 
    engine.searcher->max_neighbors_top_ = engine.max_neighbors_top_;
    engine.searcher->search_top_type = engine.search_top_type;

    engine.searcher->metrics_distance_computations_.store(0);
    engine.searcher->metrics_hops_.store(0);
    engine.searcher->metrics_distance_computations_top_.store(0);
    engine.searcher->metrics_hops_top_.store(0);

    /* perform the search */
    auto tStart = std::chrono::high_resolution_clock::now();
    engine.searcher->search_swarm(queries, engine.vec_results, engine.vec_latencies);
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
    engine.ave_distances_top = double(engine.searcher->metrics_distance_computations_top_.load()) / double(engine.num_queries);
    engine.ave_hops_top = double(engine.searcher->metrics_hops_top_.load()) / double(engine.num_queries);
    fflush(stdout);
    return engine.ave_recall; // returning the recall
  };

  // MARK: RUN
  printf("Graph: %s\n", graph_path.c_str());
  printf("Dataset, N, D, T, k, threads_per_team, num_teams, \n");
  printf("%s, %lu, %lu, ", dataset_name.c_str(), dataset.get_dataset_size(), dataset.get_dimension());
  printf("%lu, %lu, %lu, %lu, \n", engine.num_queries, k, engine.num_threads_per_team, engine.num_teams);

  printf("num_starts, bottom?, top?, top join?, ktop, btop, dtop, top_type,");
  printf("target_recall, beam_width, hops_top, dists_top, ave_hops, ave_distances, ave latency, throughput, recall\n");
  fflush(stdout);

  /* iterating through the options */
  for (size_t beam_width_top : vec_beam_width_top) {
    engine.beam_width_top_ = beam_width_top;

    for (size_t max_neighbors_top : vec_max_neighbors_top) {
      engine.max_neighbors_top_ = max_neighbors_top;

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
      // printf("num_starts, bottom?, top?, top join?, ktop, btop, dtop, top_type,");
      // printf("target_recall, beam_width, ave_hops, ave_distances, ave latency, throughput, recall\n");
      printf("%lu, %u, %u, %u, %lu, %lu, %lu, %d, ", num_starts, engine.search_bottom_, engine.search_top_, engine.search_top_join_, engine.k_top_, engine.beam_width_top_, engine.max_neighbors_top_, engine.search_top_type);
      printf("%.3f, %lu, %.2f, %.2f, %.2f, %.2f, %.4f, %.2f, %.4f\n", target_recall, beam_width, engine.ave_hops_top, engine.ave_distances_top, engine.ave_hops, engine.ave_distances, engine.ave_latency, engine.throughput, engine.ave_recall);
      fflush(stdout);
      searcher.kill_threads();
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