// Cole Foster
// Testing the success of swarm search

#include "swarm-search.hpp"
#include "eval.hpp"

#include <fstream>
#include <algorithm>
#include <vector>
#include <chrono>
using namespace swarm;

int main(int argc, char** argv) {

    size_t num_threads_per_team = 1;
    if (argc > 1) num_threads_per_team = std::atoi(argv[1]);
    size_t num_teams = 1;
    if (argc > 2) num_teams = std::atoi(argv[2]);

    // this will be the input
    DatasetName dataset_name = DatasetName::MSSPACEV1M;
    std::string dataset_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";
    std::string queries_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/query.i8bin";
    std::string gt_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/msspacev-gt-1M";
    std::string graph_path = "/users/cfoste18/scratch/ICDE/graph-MSSPACEV1M-d-64.bin";

    // load the dataset
    Dataset dataset(dataset_name, dataset_path);
    dataset.print_info();

    // load the graph
    Graph graph("", graph_path);

    // load the queries
    Eval eval(&dataset);
    std::vector<const data_t*> queries = eval.load_queries(queries_path);
    size_t testset_size = eval.get_num_queries();
    // testset_size = 1000;

    // load the gt
    eval.load_groundtruth(gt_path);
    size_t k = 10;

    // okay, now perform the search
    printf("Beam Search...\n");

    printf("Num Threads, Num Teams, Beam Width, Ave latency (ms), Throughput, Recall@%u\n", (uint) k);
    SwarmSearch searcher(&dataset, &graph);
    searcher.spawn_threads(num_threads_per_team, num_teams);
    std::vector<size_t> vec_bw = {1, 1, 2, 4, 8, 16, 32, 64, 128};
    for (auto beam_width : vec_bw) {
        searcher.set_params(k, beam_width);

        // prepare results
        std::vector<std::vector<pair_t>> vec_results(testset_size);
        std::vector<double> vec_latencies(testset_size);

        // search!!
        auto tstart = std::chrono::high_resolution_clock::now();
        searcher.search_visited(queries, vec_results, vec_latencies);
        auto tend = std::chrono::high_resolution_clock::now();
        double total_time = std::chrono::duration_cast<std::chrono::duration<double>>(tend - tstart).count();
        double throughput = (double) testset_size / total_time;

        // measure ave latency
        double ave_lat = 0;
        for (size_t q = 0; q < testset_size; q++) {
            ave_lat += vec_latencies[q];
        }
        ave_lat /= (double) testset_size;

        // measure recall@k
        double recall = eval.measure_recall(vec_results, k);
        printf("%lu, %lu, %lu, %.4f, %.2f, %.4f\n", num_threads_per_team, num_teams, beam_width, ave_lat*1000, throughput, recall);
    }
    searcher.kill_threads();

    return 0;
}

