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

#include "helper.hpp"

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
  for (int i = 0; i < argc; i++) printf("%s ", argv[i]);
  printf("\n");
  CLI::App app{"Swarm search, barebones"};

  /* dataset options */
  std::string dataset_name = "";
  app.add_option("-D,--dataset_name", dataset_name, "name of the dataset, e.g., MSSPACEV1M, MSSPACEV10M")->required();
  std::string dataset_path = "";
  app.add_option("-P,--dataset_path", dataset_path, "path to the dataset")->required();
  std::string queries_path = "";
  app.add_option("-Q,--queries_path", queries_path, "path to the queries")->required();
  std::string gt_path = "";
  app.add_option("--gt_path", gt_path, "path to the gt")->required();
  size_t num_queries = 0;
  app.add_option("-T", num_queries, "num_queries, 0 gives all");
  std::string out_directory = "";
  app.add_option("-o", out_directory, "out_directory to save results");

  /* search options */
  size_t k = 10;
  app.add_option("-k", k, "k for knn");
  std::vector<double> vec_target_recall = {0.90, 0.95, 0.99, 0.995};
  app.add_option("-a,--recall", vec_target_recall, "target recall, tuning beam width");
  std::string graph_name = "";
  app.add_option("--gn", graph_name, "type of graph to load, e.g., VAMANA or HNSW")->required();
  std::string graph_path = "";
  app.add_option("-G,--graph_path", graph_path, "path to the graph")->required();
  
  /* swarm options */
  std::vector<size_t> vec_num_threads_per_team = {1};
  app.add_option("-m,--num_threads", vec_num_threads_per_team, "vec num_threads_per_team");
  std::vector<size_t> vec_num_teams = {1};
  app.add_option("-t,--num_teams", vec_num_teams, "vec num_teams");
  size_t start_beam_width = 4;
  app.add_option("-b", start_beam_width, "starting beam_width, Use for tuning to target recall");
  size_t subset_size = 1;
  app.add_option("-S", subset_size, "num starts");

  /* search options */
  int type_starts = 0;    // -1: default, 0: no redistribution, 1: redistribute all nodes evenly, 2: redistribute closest nodes
  app.add_option("--ts", type_starts, "type_starts (redistribution policy)");
  int type_list = 0;    // -1: default, 0: visited list, 1: beam list, 2: explored list, 3: independent
  app.add_option("--tl", type_list, "type_list (list type)");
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
  printf(" * # vec_target_recall=%u\n", vec_target_recall.size());

  printf(" * # num_threads_per_team=%lu\n", vec_num_threads_per_team.size());
  printf(" * # num_teams=%lu\n", vec_num_teams.size());
  printf(" * start_beam_width=%lu\n", start_beam_width);
  printf(" * subset_size=%lu\n", subset_size);

  printf(" * type_starts=%d\n", type_starts);
  printf(" * type_list=%d\n", type_list);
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

  /* prep the engine */
  Engine engine(&DS, &searcher);
  engine.num_queries = DS.get_num_queries();
  if (num_queries > 0 && num_queries < engine.num_queries) {
    engine.num_queries = num_queries;
  }
  engine.k = k;

  /* prep the search-time parameters */
  engine.SP->k = k;
  engine.SP->beam_width = 4;     // init, varied by vec or optimization
  engine.SP->k_top = k;          // k_top = k
  if (type_starts >= 0) {
    engine.SP->type_starts = type_starts;
  }
  if (type_list >= 0) {
    engine.SP->type_list = type_list;
  }
  // engine.SP->type_edges = 0;
  engine.SP->search_top = false;

  // MARK: STARTS
  {
    size_t num_groups = 128;
    subset_size = 32*num_groups;

    /* shuffle indices in a random order */
    std::vector<index_t> indices(DS.get_dataset_size());
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rand_engine(5); // random shuffle of the dataset
    std::shuffle(indices.begin(), indices.end(), rand_engine);
    indices.resize(subset_size);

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
    engine.searcher->search(queries, engine.vec_results, engine.vec_latencies);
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

  // MARK: RUN
  printf("Graph: %s\n", graph_path.c_str());
  printf("Type Starts: %d\n", engine.SP->type_starts);
  printf("Type List: %d\n", engine.SP->type_list);

  /* prep the results saver */
  for (auto target_recall : vec_target_recall) {
    printf("Target Recall: %.4f\n", target_recall);

    /* prepare results saver */
    std::string graph_path_name = helper::filename_stem(graph_path);
    helper::Results results(dataset_name, k, target_recall, graph_path_name, "SWARM-BAREBONES"); 
    auto header_str = results.init_results_file(out_directory);
    printf("%s\n", header_str.c_str());
    fflush(stdout);
    size_t beam_width = start_beam_width;
    size_t num_iters = std::min(vec_num_threads_per_team.size(), vec_num_teams.size());
    for (size_t ii = 0; ii < num_iters; ii++) {
      engine.num_threads_per_team = vec_num_threads_per_team[ii];
      engine.num_teams = vec_num_teams[ii];
      searcher.spawn_threads(engine.num_threads_per_team, engine.num_teams); 

      /* perform optimization to hit the desired recall threshold */
      if (target_recall > 0) {
        beam_width = helper::optimize_V(eval_recall, target_recall, beam_width, 1, 10000);
      }

      /* eval and output stats , two tries*/
      if (eval_recall(beam_width) < target_recall) {
        eval_recall(beam_width);
      }

      // copying to results struct
      results.latencies = engine.vec_latencies;
      results.compute_latency_percentiles();
      results.ave_recall = engine.ave_recall;
      results.throughput = engine.throughput;
      results.ave_distances = engine.ave_distances;
      results.ave_hops = engine.ave_hops;

      // making unique search identifier
      std::string search_params_id = std::string("SWARM-BAREBONES")
                  + "-w-" + std::to_string(engine.num_threads_per_team) 
                  + "-t-" + std::to_string(engine.num_teams)
                  + "-b-" + std::to_string(beam_width);
      auto row_str = results.save_results_row(search_params_id);
      printf("%s\n", row_str.c_str());
      fflush(stdout);
      searcher.kill_threads();
    }
  }

  return 0;
}

