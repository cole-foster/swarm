// Cole Foster
// Testing the success of beam search

#include "beam-search.hpp"
#include "utils.hpp"

#include <fstream>
#include <algorithm>
#include <vector>
#include <chrono>
using namespace swarm;

void load_gt(const std::string& filename, int& read_k, 
    std::vector<std::vector<uint32_t>>& neighbors, std::vector<std::vector<float>>& distances);


int main(int argc, char** argv) {

    uint num_threads = 1;
    if (argc > 1) num_threads = (uint) std::atoi(argv[1]);

    // this will be the input
    std::string dataset_name = "MSSPACEV1M";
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
    data_t* queries = nullptr;
    size_t testset_size = 0;
    size_t dimension = 0;
    {
        load_dataset_i8bin(queries_path, queries, testset_size, dimension);
        printf(" * T=%u\n", testset_size);
    }

    // load the gt
    std::vector<std::vector<uint32_t>> gt_neighbors;
    std::vector<std::vector<float>> gt_distances;
    int gt_k;
    {
        load_gt(gt_path, gt_k, gt_neighbors, gt_distances);
    }

    // okay, now perform the search
    printf("Beam Search...\n");
    testset_size = 1000;
    size_t k = 1;

    printf("Beam Width, Latency (ms), Recall@%u\n", k);
    BeamSearch searcher(&dataset, &graph);
    searcher.spawn_threads(num_threads);
    std::vector<size_t> vec_bw = {1, 1, 2, 4, 8, 16, 32, 64, 128};
    for (auto beam_width : vec_bw) {
        searcher.set_params(k, beam_width);

        // prepare query
        std::vector<std::vector<pair_t>> vec_res(testset_size);
        std::vector<const data_t*> vec_queries(testset_size);
        for (size_t q = 0; q < testset_size; q++) {
            vec_queries[q] = queries + q*dimension;
        }

        // loop
        auto tstart = std::chrono::high_resolution_clock::now();
        searcher.search(vec_queries, vec_res);
        auto tend = std::chrono::high_resolution_clock::now();
        double total_time = std::chrono::duration_cast<std::chrono::duration<double>>(tend - tstart).count();
        double ave_latency = total_time / (double) testset_size;
        double throughput = (double) testset_size / total_time;

        // measure recall@k
        double recall = 0;
        for (size_t q = 0; q < testset_size; q++) {
            std::vector<uint32_t> gtn = gt_neighbors[q];
            if (gtn.size() > k) gtn.resize(k);

            // est res
            auto rrr = vec_res[q];
            for (unsigned i = 0; i < k; i++) {
                auto res = rrr[i];
                if (std::find(gtn.begin(), gtn.end(), res.second) != gtn.end()) {
                    recall += (1.0f);
                }
            }
        }
        recall /= (double) (testset_size * k);
        printf("%u, %.2f, %.4f, %.4f\n", (uint) beam_width, throughput, ave_latency*1000, recall);
    }
    searcher.kill_threads();

    delete[] queries;
    return 0;
}



void load_gt(const std::string& filename, int& read_k, std::vector<std::vector<uint32_t>>& neighbors, std::vector<std::vector<float>>& distances) {
    std::ifstream input_file(filename, std::ios::binary);
    if (!input_file.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }

    // Read the dataset size (first 4 bytes, i.e., an int)
    int read_queries;
    input_file.read(reinterpret_cast<char*>(&read_queries), sizeof(int));

    // Read the dimension (first 4 bytes, i.e., an int)
    input_file.read(reinterpret_cast<char*>(&read_k), sizeof(int));

    // Get the file size to determine how many vectors are in the file
    input_file.seekg(0, std::ios::end);
    size_t file_size = input_file.tellg();
    input_file.seekg(2 * sizeof(int), std::ios::beg);  // Go back to just after the dimension
    size_t ideal_file_size =
        (size_t)read_queries * (size_t)read_k * (sizeof(float) + sizeof(int));  // both index + distance
    if (file_size - 2 * sizeof(int) != ideal_file_size) {
        throw std::runtime_error("Incorrect num vectors / filesize");
    }

    // Create a container for the vectors
    neighbors.resize(read_queries, std::vector<uint32_t>(read_k));
    distances.resize(read_queries, std::vector<float>(read_k));

    // Read all the vectors
    std::vector<int> temp_vec_int(read_k);
    for (int i = 0; i < read_queries; ++i) {
        input_file.read(reinterpret_cast<char*>(temp_vec_int.data()), read_k * sizeof(int));
        for (size_t d = 0; d < read_k; d++) {
            neighbors[i][d] = (uint32_t)(temp_vec_int[d]);
        }
    }

    // Read all the vectors
    std::vector<float> temp_vec_float(read_k);
    for (int i = 0; i < read_queries; ++i) {
        input_file.read(reinterpret_cast<char*>(temp_vec_float.data()), read_k * sizeof(float));
        for (size_t d = 0; d < read_k; d++) {
            distances[i][d] = (float)(temp_vec_float[d]);
        }
    }

    input_file.close();
    return;
}
