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
using namespace swarm;

struct Engine {
  datasets::Dataset<float>* dataset;
  SwarmSearch* searcher;

  /* params */
  size_t num_threads_per_team = 1;
  size_t num_teams = 1;
  std::string search_type = "v";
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
  double explored_unique = 0;
  double visited_unique = 0;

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
  std::string graph_name = "HNSW";
  app.add_option("--gn", graph_name, "path to the graph");
  std::string graph_path = "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-32-e-800.graph";
  app.add_option("-G,--graph_path", graph_path, "path to the graph");

  /* swarm options */
  std::vector<size_t> vec_num_threads_per_team = {1};
  app.add_option("-m,--num_threads", vec_num_threads_per_team, "vec_num_threads_per_team");
  std::vector<size_t> vec_num_teams = {1};
  app.add_option("-t,--num_teams", vec_num_teams, "vector for num_teams");
  std::string search_type = "v";
  app.add_option("-s", search_type, "i: independent, e: explored, b: beam, v:visited");
  size_t max_tally = 0;
  // app.add_option("--mt", max_tally, "max_tally");
  std::vector<size_t> vec_beam_width = {32};
  app.add_option("-b", vec_beam_width, "beam_width for swarm search");
  CLI11_PARSE(app, argc, argv);
  // if (max_tally == 0) max_tally = num_threads_per_team; 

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

  /* prep the Engine */
  Engine engine;
  engine.dataset = &DS;
  engine.searcher = &searcher;
  engine.k = k;
  engine.num_queries = DS.get_num_queries();
  engine.search_type = search_type;
  engine.max_tally = max_tally;

  // MARK: EVAL
  /* setup the evaluation lambda function */
  auto eval_recall = [&engine](size_t beam_width) {
    std::vector<const float*> queries = engine.dataset->get_queries();
    engine.searcher->set_params(engine.k, beam_width, engine.max_tally);
    engine.searcher->metrics_distance_computations_.store(0);
    engine.searcher->metrics_hops_.store(0);
    engine.searcher->metrics_explored_unique_.store(0);
    engine.searcher->metrics_visited_unique_.store(0);

    /* perform the search */
    auto tStart = std::chrono::high_resolution_clock::now();
    if (engine.search_type == "i") {
      engine.searcher->search_independent(queries, engine.vec_results, engine.vec_latencies);
    } else if (engine.search_type == "e") {
      engine.searcher->search_explored(queries, engine.vec_results, engine.vec_latencies);
    } else if (engine.search_type == "b") {
      engine.searcher->search_beam(queries, engine.vec_results, engine.vec_latencies);
    } else if (engine.search_type == "v") {
      engine.searcher->search_visited(queries, engine.vec_results, engine.vec_latencies);
    } else {
      throw std::runtime_error("unknown search option: " + engine.search_type);
    }
    auto tEnd = std::chrono::high_resolution_clock::now();

    /* record metrics */
    double total_time = std::chrono::duration<double>(tEnd - tStart).count();
    engine.throughput = (double) engine.num_queries / total_time;
    engine.ave_latency = 0;
    for (double val : engine.vec_latencies) engine.ave_latency += val;
    engine.ave_latency /= (double) engine.num_queries;
    engine.ave_recall = engine.dataset->compute_recall(engine.vec_results, engine.k, true);
    engine.ave_distances = double(engine.searcher->metrics_distance_computations_.load()) / double(engine.num_queries);
    engine.ave_hops = double(engine.searcher->metrics_hops_.load()) / double(engine.num_queries);
    engine.explored_unique = double(engine.searcher->metrics_explored_unique_.load()) / double(engine.num_queries);
    engine.visited_unique = double(engine.searcher->metrics_visited_unique_.load()) / double(engine.num_queries);
    return engine.ave_recall; // returning the recall
  };

  // MARK: OPT
  /* Optimize for each level of recall */
  printf("Graph: %s\n", graph_path.c_str());
  printf("Dataset, N, D, T, k, threads_per_team, num_teams, search_type, max_tally, beam_width, explored, visited, ave_hops, ave_distances, ave latency, throughput, recall\n");
  fflush(stdout);

  /* scenario type */
  size_t num_runs;
  if (vec_num_threads_per_team.size() == 1) { /* run through the beam sizes for one scenario */
    num_runs = vec_beam_width.size();
  } else {
    num_runs = std::min(std::min(vec_num_threads_per_team.size(), vec_num_teams.size()), vec_beam_width.size());
  }

  /* run each scenario  */
  for (size_t i = 0; i < num_runs; i++) {
    size_t beam_width;
    if (vec_num_threads_per_team.size() == 1) { /* run through the beam sizes for one scenario */
      engine.num_threads_per_team = vec_num_threads_per_team[0];
      engine.num_teams = vec_num_teams[0];
      beam_width = vec_beam_width[i];
    } else {
      engine.num_threads_per_team = vec_num_threads_per_team[i];
      engine.num_teams = vec_num_teams[i];
      beam_width = vec_beam_width[i];
    }
    searcher.spawn_threads(engine.num_threads_per_team, engine.num_teams); 

    /* eval and output stats */
    // eval_recall(beam_width); // skip warmup trial
    eval_recall(beam_width);

    /* print the stats */
    printf("%s, %lu, %lu, ", dataset_name.c_str(), dataset.get_dataset_size(), dataset.get_dimension());
    printf("%lu, %lu, %lu, %lu, %s, %lu, ", engine.num_queries, k, engine.num_threads_per_team, engine.num_teams, search_type.c_str(), max_tally);
    printf("%lu, %.2f, %.2f, %.2f, %.2f, %.4f, %.2f, %.4f\n", beam_width, engine.explored_unique, engine.visited_unique, engine.ave_hops, engine.ave_distances, engine.ave_latency, engine.throughput, engine.ave_recall);
    fflush(stdout);
    searcher.kill_threads();
  }

  return 0;
}
