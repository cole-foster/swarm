// Cole Foster

#include <CLI11.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <datasets.hpp>
#include <fstream>
#include <graphs.hpp>
#include <swarm/start-nodes.hpp>
#include <swarm/swarm-search.hpp>
#include <vector>
using namespace swarm;

#include "helper.hpp"

struct Engine {
  const datasets::Matrix* queries;
  const datasets::GroundTruth* ground_truth;
  SwarmSearch* searcher;
  SwarmSearchParams* SP;
  size_t num_threads_per_team = 1;
  size_t num_teams = 1;

  Engine(const datasets::Matrix* query_matrix, const datasets::GroundTruth* gt, SwarmSearch* alg) {
    queries = query_matrix;
    ground_truth = gt;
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
  CLI::App app{"Swarm search"};

  /* dataset options */
  std::string dataset_name = "";
  app.add_option("-D,--dataset_name", dataset_name, "optional dataset label used for result files");
  std::string dataset_path = "";
  app.add_option("-P,--dataset_path", dataset_path, "path to the dataset")->required();
  std::string queries_path = "";
  app.add_option("-Q,--queries_path", queries_path, "path to the queries")->required();
  std::string gt_path = "";
  app.add_option("--gt_path", gt_path, "path to the gt")->required();
  std::string data_type_name = "";
  app.add_option("--data_type", data_type_name, "on-disk vector type: float, int8, or uint8")->required();
  size_t num_queries = 0;
  app.add_option("-T", num_queries, "num_queries, 0 gives all");
  std::string out_directory = "";
  app.add_option("-o", out_directory, "out_directory to save results");
  std::string method_name = "SWARM";
  app.add_option("--method", method_name, "method_name for saving results");

  /* search options */
  size_t k = 10;
  app.add_option("-k", k, "k for knn");
  std::string space_name = "";
  app.add_option("--space", space_name, "distance space: l2 or ip")->required();
  std::vector<double> vec_target_recall = {0.95};
  app.add_option("-a,--recall", vec_target_recall, "target recall for active parameter tuning");
  std::string graph_name = "";
  app.add_option("--gn", graph_name, "type of graph to load, e.g., VAMANA or HNSW")->required();
  std::string graph_path = "";
  app.add_option("-G,--graph_path", graph_path, "path to the graph")->required();

  /* swarm options */
  std::vector<size_t> vec_num_threads_per_team = {1};
  app.add_option("-m,--num_threads", vec_num_threads_per_team, "vec num_threads_per_team");
  std::vector<size_t> vec_num_teams = {1};
  app.add_option("-t,--num_teams", vec_num_teams, "vec num_teams");
  size_t start_beam_width = 32;
  app.add_option("-b", start_beam_width, "starting beam_width, Use for tuning to target recall");
  std::vector<size_t> vec_beam_width = {};
  app.add_option("--vec_b", vec_beam_width, "one beam width per (-m, -t) configuration; non-empty avoids optimization");
  float gamma = MAX_FLOAT;
  CLI::Option* gamma_option =
      app.add_option("-g,--gamma", gamma, "initial adaptive gamma; doubled as needed before binary search");
  std::vector<float> vec_gamma = {};
  app.add_option("--vec_g", vec_gamma, "adaptive gamma values to sweep");
  std::string threshold_mode_name = "BEST";
  CLI::Option* threshold_mode_option = app.add_option("--threshold_mode,--dk-mode", threshold_mode_name,
                                                      "adaptive swarm bound: OWN_K, MIN_K, MAX_KW, BEST, RANK, or EXACT");
  bool work_stealing = false;
  app.add_flag("--work_stealing", work_stealing,
               "allow idle workers to claim unexplored candidates from active workers");

  CLI11_PARSE(app, argc, argv);

  if (vec_num_threads_per_team.size() != vec_num_teams.size()) {
    fprintf(stderr, "--num_threads and --num_teams must have the same number of values\n");
    return 2;
  }
  if (!vec_beam_width.empty() &&
      (vec_beam_width.size() != vec_num_threads_per_team.size() || vec_beam_width.size() != vec_num_teams.size())) {
    fprintf(stderr, "--vec_b must have one value for each (--num_threads, --num_teams) configuration\n");
    return 2;
  }
  if (k == 0) {
    fprintf(stderr, "-k must be greater than zero\n");
    return 2;
  }
  if (gamma_option->count() > 0 && !vec_gamma.empty()) {
    fprintf(stderr, "--gamma and --vec_g are mutually exclusive\n");
    return 2;
  }
  if ((gamma_option->count() > 0 || !vec_gamma.empty()) && !vec_beam_width.empty()) {
    fprintf(stderr, "adaptive gamma cannot be combined with --vec_b because adaptive search ignores beam width\n");
    return 2;
  }
  auto valid_gamma = [](float value) { return std::isfinite(value) && value >= 0.0f && value <= 1.0f; };
  if (gamma_option->count() > 0 && !valid_gamma(gamma)) {
    fprintf(stderr, "--gamma must be a finite value in [0, 1]\n");
    return 2;
  }
  if (gamma_option->count() > 0 && gamma == 0.0f &&
      std::any_of(vec_target_recall.begin(), vec_target_recall.end(), [](double recall) { return recall > 0.0; })) {
    fprintf(stderr, "--gamma must be greater than zero when optimizing recall\n");
    return 2;
  }
  for (float value : vec_gamma) {
    if (!valid_gamma(value)) {
      fprintf(stderr, "--vec_g values must be finite and in [0, 1]\n");
      return 2;
    }
  }
  if (threshold_mode_option->count() > 0 && gamma_option->count() == 0 && vec_gamma.empty()) {
    fprintf(stderr, "--threshold_mode requires --gamma or --vec_g\n");
    return 2;
  }
  swarm::ThresholdMode threshold_mode;
  try {
    threshold_mode = swarm::threshold_mode_from_string(threshold_mode_name);
  } catch (const std::exception& error) {
    fprintf(stderr, "%s\n", error.what());
    return 2;
  }

  datasets::DataType data_type = datasets::DataType::Float;
  try {
    data_type = datasets::to_data_type(data_type_name);
  } catch (const std::exception& error) {
    fprintf(stderr, "%s\n", error.what());
    return 2;
  }
  const swarm::DistanceType distance_type = swarm::to_DistanceType(space_name);
  if (distance_type == swarm::DistanceType::invalid) {
    fprintf(stderr, "Unknown space '%s'; expected l2 or ip\n", space_name.c_str());
    return 2;
  }
  if (dataset_name.empty()) {
    dataset_name = helper::filename_stem(dataset_path);
  }

  // MARK: LOAD
  printf("Loading dataset...\n");
  fflush(stdout);
  datasets::Matrix base = datasets::Matrix::load(dataset_path, data_type);
  datasets::MatrixLoadOptions query_options;
  query_options.maximum_rows = num_queries;
  datasets::Matrix queries = datasets::Matrix::load(queries_path, data_type, query_options);
  datasets::GroundTruth ground_truth = datasets::GroundTruth::load(gt_path);

  if (base.dimension() != queries.dimension()) {
    throw std::runtime_error("Base and query dimensions do not match: " + std::to_string(base.dimension()) +
                             " != " + std::to_string(queries.dimension()));
  }
  if (ground_truth.rows() < queries.rows()) {
    throw std::runtime_error("Ground truth contains fewer rows than the selected queries");
  }
  if (ground_truth.neighbors_per_query() < k) {
    throw std::runtime_error("Ground truth contains fewer than k neighbors");
  }
  printf("Dataset: %s\n", dataset_name.c_str());
  printf(" * source type: %s\n", datasets::to_string(data_type).c_str());
  printf(" * rows: %lu\n", base.rows());
  printf(" * queries: %lu\n", queries.rows());
  printf(" * dimension: %lu\n", base.dimension());

  printf("Loading graph...\n");
  fflush(stdout);
  graphs::Graph G;
  G.load(graph_path, graphs::to_GraphName(graph_name));

  // MARK: SWARM
  if (G.get_dataset_size() != base.rows()) {
    throw std::runtime_error("Graph vertex count does not match the number of base vectors");
  }
  Dataset dataset(base.data(), base.rows(), base.dimension(), distance_type);
  dataset.print_info();
  Graph graph(G.get_graph(), G.get_dataset_size(), G.get_max_degree());
  graph.print_info();
  graph.validate();

  /* setup the searcher */
  printf("Setup searcher...\n");
  fflush(stdout);
  SwarmSearch searcher(&dataset, &graph);

  /* prep the engine */
  Engine engine(&queries, &ground_truth, &searcher);
  engine.num_queries = queries.rows();
  engine.k = k;
  engine.SP->k = k;
  engine.SP->beam_width = start_beam_width;  // init, varied by vec or optimization
  engine.SP->threshold_mode = threshold_mode;
  engine.SP->work_stealing = work_stealing;

  // MARK: EVAL
  /* setup the evaluation lambda function */
  auto run_search = [&engine]() {
    engine.reset();

    /* prep the queries */
    std::vector<const float*> queries = engine.queries->row_pointers();

    /* prep the stats */
    engine.searcher->metrics_distance_computations_.store(0);
    engine.searcher->metrics_hops_.store(0);

    /* perform the search */
    auto tStart = std::chrono::high_resolution_clock::now();
    engine.searcher->search(queries, engine.vec_results, engine.vec_latencies);
    auto tEnd = std::chrono::high_resolution_clock::now();

    /* record metrics */
    double total_time = std::chrono::duration<double>(tEnd - tStart).count();
    engine.throughput = (double)engine.num_queries / total_time;
    engine.ave_latency = 0;
    for (double val : engine.vec_latencies) engine.ave_latency += val;
    engine.ave_latency /= (double)engine.num_queries;
    engine.ave_recall = engine.ground_truth->compute_recall(engine.vec_results, engine.k);
    engine.ave_hops = double(engine.searcher->metrics_hops_.load()) / double(engine.num_queries);
    engine.ave_distances = double(engine.searcher->metrics_distance_computations_.load()) / double(engine.num_queries);
    return engine.ave_recall;  // returning recall
  };
  auto eval_beam_width = [&engine, &run_search](size_t beam_width) {
    engine.SP->beam_width = beam_width;
    engine.SP->gamma = MAX_FLOAT;
    return run_search();
  };
  auto eval_gamma = [&engine, &run_search](float gamma_value) {
    engine.SP->gamma = gamma_value;
    return run_search();
  };

  // MARK: RUN
  printf("Graph: %s\n", graph_path.c_str());
  fflush(stdout);

  /* Prepare one results file for all target recall values. */
  std::string graph_path_name = helper::filename_stem(graph_path);
  helper::Results results(dataset_name, k, 0.0, graph_path_name, method_name, "", true);
  const bool adaptive_mode = gamma_option->count() > 0 || !vec_gamma.empty();
  results.search_parameter_name = adaptive_mode ? "gamma" : "beam_width";
  if (adaptive_mode) {
    printf("Adaptive threshold mode: %s\n", swarm::threshold_mode_name(threshold_mode));
  }
  auto header_str = results.init_results_file(out_directory);
  printf("%s\n", header_str.c_str());
  fflush(stdout);

  auto save_current_results = [&]() {
    results.latencies = engine.vec_latencies;
    results.compute_latency_percentiles();
    results.ave_recall = engine.ave_recall;
    results.throughput = engine.throughput;
    results.ave_distances = engine.ave_distances;
    results.ave_hops = engine.ave_hops;
    results.search_parameter_value = engine.SP->gamma == MAX_FLOAT ? static_cast<double>(engine.SP->beam_width)
                                                                   : static_cast<double>(engine.SP->gamma);

    std::string search_params_id =
        method_name + "-w-" + std::to_string(engine.num_threads_per_team) + "-t-" + std::to_string(engine.num_teams);
    search_params_id += engine.SP->work_stealing ? "-ws-on" : "-ws-off";
    if (engine.SP->gamma == MAX_FLOAT) {
      search_params_id += "-b-" + std::to_string(engine.SP->beam_width);
    } else {
      search_params_id += "-g-" + std::to_string(engine.SP->gamma);
      search_params_id += "-dk-" + std::string(swarm::threshold_mode_name(engine.SP->threshold_mode));
    }
    auto row_str = results.save_results_row(search_params_id);
    printf("%s\n", row_str.c_str());
#ifdef SWARM_METRICS_RUNNER
    const size_t total_threads = engine.num_threads_per_team * engine.num_teams;
    ProcessWorkerMetrics worker_metrics(total_threads, engine.num_threads_per_team, engine.num_teams,
                                        engine.num_queries);
    worker_metrics.process_and_print(engine.searcher->get_per_worker_query_stats(), search_params_id);
#endif
    fflush(stdout);
  };

  for (auto target_recall : vec_target_recall) {
    printf("Target Recall: %.4f\n", target_recall);
    results.target_recall = target_recall;
    size_t beam_width = start_beam_width;
    const size_t num_iters = vec_num_threads_per_team.size();
    for (size_t ii = 0; ii < num_iters; ii++) {
      engine.num_threads_per_team = vec_num_threads_per_team[ii];
      engine.num_teams = vec_num_teams[ii];
      results.threads_per_query = engine.num_threads_per_team;
      searcher.spawn_threads(engine.num_threads_per_team, engine.num_teams);

      if (!vec_gamma.empty()) {
        for (size_t index = 0; index < vec_gamma.size(); ++index) {
          if (index == 0) {
            for (int warmup = 0; warmup < 3; ++warmup) eval_gamma(vec_gamma[index]);
          }
          eval_gamma(vec_gamma[index]);
          save_current_results();
        }
        searcher.kill_threads();
        continue;
      }

      if (gamma_option->count() > 0) {
        if (target_recall > 0.0) {
          helper::optimize_gamma(eval_gamma, target_recall, gamma);
        } else {
          eval_gamma(gamma);
          printf("Selected gamma: %.6f, Recall: %.6f\n", engine.SP->gamma, engine.ave_recall);
        }
        // An unreachable target leaves the measured state at gamma 1.0, so
        // the boundary result is still recorded in the output file.
        save_current_results();
        searcher.kill_threads();
        continue;
      }

      engine.SP->gamma = MAX_FLOAT;

      /* optimization process */
      if (vec_beam_width.size() == 0) {
        /* perform optimization to hit the desired recall threshold */
        if (target_recall > 0) {
          beam_width = helper::optimize_V(eval_beam_width, target_recall, beam_width, 1, 10000);
        }

        /* eval again */
        eval_beam_width(beam_width);

        save_current_results();

        /* just running for the beam widths */
      } else {
        // Each fixed beam width corresponds to the current (threads, teams)
        // configuration and bypasses recall optimization entirely.
        beam_width = vec_beam_width[ii];
        for (int warmup = 0; warmup < 3; ++warmup) {
          eval_beam_width(beam_width);
        }
        eval_beam_width(beam_width);

        save_current_results();
      }
      searcher.kill_threads();
    }
  }

  return 0;
}
