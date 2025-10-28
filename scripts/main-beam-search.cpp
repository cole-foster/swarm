// Cole Foster
// Testing the success of beam search

#include "beam-search.hpp"
#include "eval.hpp"

#include <fstream>
#include <algorithm>
#include <vector>
#include <chrono>
using namespace swarm;


int main(int argc, char** argv) {

    uint num_threads = 1;
    if (argc > 1) num_threads = (uint) std::atoi(argv[1]);

    // this will be the input
    DatasetName dataset_name = DatasetName::MSSPACEV1M;
    std::string dataset_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";
    std::string graph_path = "/users/cfoste18/scratch/ICDE/graph-MSSPACEV1M-d-64.bin";
    std::string queries_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/query.i8bin";
    std::string gt_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/msspacev-gt-1M";

    // load the dataset
    Dataset dataset(dataset_name, dataset_path);
    dataset.print_info();

    // load the graph
    Graph graph("", graph_path);

    // load the queries
    Eval eval(&dataset);
    std::vector<const data_t*> queries = eval.load_queries(queries_path);
    size_t testset_size = eval.get_num_queries();

    // load the gt
    eval.load_groundtruth(gt_path);
    size_t k = 10;

    // okay, now perform the search
    printf("Beam Search...\n");

    printf("Beam Width, Total Time (s), Throughput, Recall@%u\n", (uint) k);
    BeamSearch searcher(&dataset, &graph);
    searcher.spawn_threads(num_threads);
    // std::vector<size_t> vec_bw = {1, 1, 2, 4, 8, 16, 32, 64, 128};
    std::vector<size_t> vec_bw = {1, 128, 256, 512, 1024};
    for (auto beam_width : vec_bw) {
        searcher.set_params(k, beam_width);

        // prepare query
        std::vector<std::vector<pair_t>> vec_res(testset_size);
        std::vector<double> vec_latencies(testset_size);

        // loop
        auto tstart = std::chrono::high_resolution_clock::now();
        searcher.search(queries, vec_res, vec_latencies);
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
        double recall = eval.measure_recall_duplicates(vec_res, k);
        printf("%u, %.2f, %.4f, %.4f\n", (uint) beam_width, throughput, ave_lat*1000, recall);
    }
    searcher.kill_threads();

    return 0;
}
