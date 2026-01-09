// Cole Foster

#include <algorithm>
#include <chrono>
#include <fstream>
#include <vector>
#include <CLI11.hpp>
#include <omp.h>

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
  size_t max_steps = 10000;
  size_t max_tally = 0;
  size_t top_beam_width = 1;
  size_t top_max_degree = 32;
  bool top_disjoint = false;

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

  double ave_recall_pivots = 0;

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
  // std::string search_type = "v";
  // app.add_option("-s", search_type, "i: independent, e: explored, b: beam, v:visited");
  size_t max_tally = 0;
  // app.add_option("--mt", max_tally, "max_tally");
  size_t beam_width = 32;
  app.add_option("-b", beam_width, "starting beam_width");

  /* top graph options */
  std::string top_graph_name = "NONE";
  app.add_option("--top_gn", top_graph_name, "name of top_graph");
  std::string top_graph_path = ""; //"/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-1024.graph";
  app.add_option("--top_gp", top_graph_path, "path to the graph");
  std::string top_graph_pivots = ""; //"/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-1024.pivots";
  app.add_option("--top_pivs", top_graph_pivots, "path to pivot ordering");
  size_t subset_size = 1024;
  app.add_option("--ss", subset_size, "subset_size for top graph");
  std::vector<size_t> vec_top_max_degree = {32};
  app.add_option("--top_deg", vec_top_max_degree, "max degree of top graph");
  std::vector<size_t> vec_top_beam_width = {1};
  app.add_option("--top_beam", vec_top_beam_width, "top_beam_width");
  
  /* start node options */
  size_t num_starts = 16; // within the top graph
  app.add_option("--num_starts", num_starts, "num random start nodes for each search");
  CLI11_PARSE(app, argc, argv);

  printf("Beginning... ...\n");

  /* load the dataset, queries, GT, etc from file */
  datasets::Dataset<float> DS;
  DS.load_dataset(datasets::to_DatasetName(dataset_name), dataset_path);
  DS.print_info();
  DS.load_queries(datasets::to_DatasetName(dataset_name), queries_path);
  DS.load_groundtruth(datasets::to_DatasetName(dataset_name), gt_path);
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

  // MARK: STARTS
  /* setup the searcher */
  printf("Setup searcher...\n");
  SwarmSearch searcher(&dataset, &graph);
  Graph* top_graph = nullptr;

  /* prep the Engine */
  Engine engine;
  engine.dataset = &DS;
  engine.searcher = &searcher;
  engine.num_queries = DS.get_num_queries();
  // engine.search_type = search_type;
  engine.max_tally = max_tally;
  engine.k = k;

  /* for disjoint recall calc */
  size_t max_things = vec_num_threads_per_team.back();
  std::vector<index_t> pivot_list_disjoint;


  /* add hierarchy if needed */
  if (graphs::file_exists(top_graph_path)) {
    printf("Adding top layer graph \n");
    graphs::Graph top_G;
    top_G.load(top_graph_path, graphs::to_GraphName(top_graph_path));
    top_graph = new Graph(top_G.get_graph(), top_G.get_dataset_size(), top_G.get_max_degree());
    top_graph->print_info();
    top_graph->fix();
    searcher.set_top_layer_graph(top_graph);
    if (graphs::file_exists(top_graph_pivots)) { /* multi-hierarchy start nodes */
      printf("* selecting from separate components\n");
      engine.top_disjoint = true;

      std::vector<uint> pivot_ordering;
      graphs::load_array(top_graph_pivots, pivot_ordering);
      pivot_list_disjoint.insert(pivot_list_disjoint.end(), pivot_ordering.begin(), pivot_ordering.begin()+ max_things*subset_size);
      printf(" * num_pivs=%lu\n", pivot_list_disjoint.size());

      size_t num_subsets = static_cast<size_t>(std::floor(double(DS.get_dataset_size()) / double(subset_size)));
      printf(" * subset_size=%lu\n", subset_size);
      printf(" * num_subsets=%lu\n", num_subsets);

      /* build the subsets */
      size_t subset_id = 0;
      for (uint i = 0; i < swarm::MAX_CORES; i++) {
        if (subset_id >= num_subsets) subset_id = 0;

        /* defing the subset */
        std::vector<uint> subset;
        for (uint j = 0; j < (uint) subset_size; j++) {
          subset.push_back(pivot_ordering[subset_id*subset_size + j]);
        }

        // select a random group of them for start nodes
        std::vector<uint> indices(subset_size);
        std::iota(indices.begin(), indices.end(), 0);
        std::mt19937 rand_engine(i);
        std::shuffle(indices.begin(), indices.end(), rand_engine);

        /* select the starts */
        std::vector<uint> start_nodes;
        for (uint j = 0; j < num_starts; j++) {
          if (j >= indices.size()) break;
          start_nodes.push_back(subset[indices[j]]);
        }

        /* set it */
        searcher.set_start_nodes_top(i, start_nodes);
        subset_id++;
      }
    } else {
      printf("Selecting for random, top graph\n");
      engine.top_disjoint = false;
      StartNodes start_selector(top_graph);
      for (uint i = 0; i < swarm::MAX_CORES; i++) {
        auto starts = start_selector.select_random(num_starts, i);
        searcher.set_start_nodes_top(i, starts);
      }
    }
  } else {
    throw std::runtime_error("invalid top graph file");
  }
  fflush(stdout);

  /* ground truth closest pivots */
  printf("Computing GT for closest pivots\n");
  std::vector<std::vector<index_t>> gt_closest_pivots;
  {
    std::vector<index_t> pivot_ids;
    if (pivot_list_disjoint.size() == 0) {
      for (index_t i = 0; i < top_graph->get_dataset_size(); i++) {
        index_t num_neighbors = top_graph->get_num_neighbors(i);
        if (num_neighbors > 0) {
          pivot_ids.push_back(i);
        }
      }
    } else {
      pivot_ids = pivot_list_disjoint;
    }
    size_t num_pivots = pivot_ids.size();
    printf("* num_pivots = %lu\n", num_pivots);

    /* compute the ground truth */
    std::vector<const float*> queries = DS.get_queries();
    size_t num_queries = queries.size();
    gt_closest_pivots.resize(num_queries);

#pragma omp parallel for
    for (index_t q = 0; q < num_queries; q++) {
      const float* query_ptr = queries[q];
      
      /* compute the closest pivots */
      size_t m = 32;
      std::priority_queue<std::pair<float,index_t>> pq;
      for (index_t p = 0; p < num_pivots; p++) {
        index_t pivot = pivot_ids[p];
        float dist = DS.compute_distance(query_ptr, DS.get_data_ptr(pivot));
        if (pq.size() < m || dist < pq.top().first) {
          pq.emplace(dist, pivot);
          if (pq.size() > m) pq.pop();
        }
      }

      /* save, in order */
      while (pq.size() > m) pq.pop();
      gt_closest_pivots[q].resize(m);
      for (int i = (int) m-1; i >= 0; i--) {
        gt_closest_pivots[q][i] = pq.top().second;
        pq.pop();
      }
    }
    printf("Done with GT pivots\n");
  }
  fflush(stdout);

  // MARK: PIVOTS
  /* setup the evaluation lambda function */
  auto eval_recall_pivots = [&engine, &gt_closest_pivots]() {
    std::vector<const float*> queries = engine.dataset->get_queries();
    engine.searcher->set_params( /* k=32 */ 32, /* beam (any) */ 32, engine.max_steps, engine.max_tally); 
    int m = 32;
    engine.searcher->set_params_top(/* k=32 */ 32, engine.top_beam_width, engine.top_max_degree);
    engine.searcher->metrics_distance_computations_.store(0);
    engine.searcher->metrics_hops_.store(0);
    engine.searcher->metrics_distance_computations_top_.store(0);
    engine.searcher->metrics_hops_top_.store(0);

    /* perform the search */
    auto tStart = std::chrono::high_resolution_clock::now();
    if (engine.searcher->has_top_layer_graph()) {
      if (engine.top_disjoint) {
        // printf("this one...\n");
        engine.searcher->search_hierarchy_multi(queries, engine.vec_results, engine.vec_latencies);
      } else {
        engine.searcher->search_hierarchy(queries, engine.vec_results, engine.vec_latencies);
      }
    } else {
      throw std::runtime_error("No top graph initialized");
    }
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

    /* recall on pivots */
    engine.ave_recall_pivots = 0;
    size_t total_hits = 0;
    for (size_t q = 0; q < engine.num_queries; q++) {
      std::vector<index_t> gt_neighbors = gt_closest_pivots[q];
      gt_neighbors.resize(engine.num_threads_per_team);
      std::vector<pair_t> est_set = engine.vec_results[q];
      est_set.resize(engine.num_threads_per_team);
      for (pair_t res : est_set) {
        index_t index = res.second;
        if (std::find(gt_neighbors.begin(), gt_neighbors.end(), index) != gt_neighbors.end()) {
          total_hits++;
        }
      }
    }
    engine.ave_recall_pivots = double(total_hits) / double(engine.num_queries * engine.num_threads_per_team);
    return engine.ave_recall_pivots; // returning the recall
  };



  // MARK: RUN
  printf("Graph: %s\n", graph_path.c_str());
  printf("Top Graph: %s\n", top_graph_path.c_str());
  printf("Dataset, N, D, T, k, threads_per_team, num_teams, subset_size, top_degree, num_starts, target_recall, top_beam_width, beam_width, ave_hops_top, ave_distances_top, ave_hops, ave_distances, ave latency, throughput, recall, recall_pivots\n");
  fflush(stdout);

  /* Optimize for each level of recall */
  for (size_t top_max_degree : vec_top_max_degree) {
    engine.top_max_degree = top_max_degree;
    bool stop = false;

    for (size_t top_beam_width : vec_top_beam_width) {
      engine.top_beam_width = top_beam_width;
      if (stop) break;

      /* optimize for each pair */
      size_t num_ops = std::min(vec_num_threads_per_team.size(), vec_num_teams.size());
      for (size_t i = 0; i < num_ops; i++) {
        engine.num_threads_per_team = vec_num_threads_per_team[i];
        engine.num_teams = vec_num_teams[i];
        searcher.spawn_threads(engine.num_threads_per_team, engine.num_teams); 

        /* perform optimization to hit the desired recall threshold */
        // top_beam_width = optimize_V(eval_recall_pivots, target_recall, top_beam_width, 1, 1024);

        /* eval and output stats */
        double out = eval_recall_pivots();

        /* print the stats */
        printf("%s, %lu, %lu, ", dataset_name.c_str(), dataset.get_dataset_size(), dataset.get_dimension());
        printf("%lu, %lu, %lu, %lu, %lu, %lu, %lu, ", engine.num_queries, k, engine.num_threads_per_team, engine.num_teams, subset_size, top_max_degree, num_starts);
        printf("%.3f, %lu, %lu, %.2f, %.2f, %.2f, %.2f, %.4f, %.2f, %.4f, %.4f\n", target_recall, top_beam_width, beam_width, engine.ave_hops_top, engine.ave_distances_top, engine.ave_hops, engine.ave_distances, engine.ave_latency, engine.throughput, engine.ave_recall, engine.ave_recall_pivots);
        fflush(stdout);
        searcher.kill_threads();
        if (out >= 0.999) stop = true;
      }
    }
  }

  if (top_graph) delete top_graph;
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