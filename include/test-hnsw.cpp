/**
 * @file test-hnsw.cpp
 * @author Cole Foster
 * @brief
 * @version 0.1
 * @date 2024-02-05
 *
 * @copyright Copyright (c) 2024
 *
 */

#include <chrono>
#include <unordered_set>
#include <vector>
#include <thread>

#include "hnswlib/hnswlib.h"
#include "../utils/CLI11.hpp"
#include "../utils/datasets.hpp"
typedef unsigned uint;

// test parameters
std::string dataset = "";
std::string metric;
uint dimension = 16;
uint dataset_size = 100000;
uint testset_size = 1000;
float* data_pointer;
float* test_pointer;

// HNSW parameters
int M = 20;
int ef_construction = 100;
uint num_threads = 0;
template<class Function> inline void ParallelFor(uint start, uint end, uint numThreads, Function fn);

// test params
int k = 1;
int test_warmup_trials = 3;
int test_ave_trials = 3;


void read_fbin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size);
void read_u8bin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size);
std::vector<std::vector<uint>> read_groundtruth(const std::string& filename);


int main(int argc, char** argv) {
    CLI::App app{"HNSW"};
    app.add_option("-d,--dataset", dataset, "dataset");
    app.add_option("-D,--dimension", dimension, "dimension");
    app.add_option("-N,--dataset_size", dataset_size, "Dataset Size");
    app.add_option("-T,--testset_size", testset_size, "Testset Size");

    app.add_option("-k,--k", k, "k");
    app.add_option("-M,--M", M, "M");
    app.add_option("-E,--ef_construction", ef_construction, "ef_construction");
    app.add_option("-n,--num_threads", num_threads, "num_threads");
    CLI11_PARSE(app, argc, argv);
    std::chrono::high_resolution_clock::time_point tStart, tEnd;

    // create and store dataset for guarenteed repeatability
    hnswlib::SpaceInterface<float>* space;
    std::vector<std::vector<uint>> knn_gt; 
    if (dataset == "sift") {
        std::string dataset_path = "/users/cfoste18/scratch/datasets/bigann/base.1B.u8bin.crop_nb_10000000";
        read_u8bin(dataset_path, data_pointer, dimension, dataset_size);

        std::string query_path = "/users/cfoste18/scratch/datasets/bigann/query.public.10K.u8bin";
        read_u8bin(query_path, test_pointer, dimension, testset_size);

        std::string gt_path = "/users/cfoste18/scratch/datasets/bigann/bigann-10M";
        knn_gt = read_groundtruth(gt_path);

        space = new hnswlib::L2Space(dimension);
        
    } else if (dataset == "deep") {
        std::string dataset_path = "/users/cfoste18/scratch/datasets/deep1b/base.1B.fbin.crop_nb_10000000";
        read_fbin(dataset_path, data_pointer, dimension, dataset_size);

        std::string query_path = "/users/cfoste18/scratch/datasets/deep1b/query.public.10K.fbin";
        read_fbin(query_path, test_pointer, dimension, testset_size);

        std::string gt_path = "/users/cfoste18/scratch/datasets/deep1b/deep-10M";
        knn_gt = read_groundtruth(gt_path);

        space = new hnswlib::L2Space(dimension);
    }

    // load index if available, create and save if not
    hnswlib::HierarchicalNSW<float>* alg_hnsw;
    double time_index = 0;
    std::string index_path = "/users/cfoste18/scratch/indexes/hnsw/hnsw-" + dataset 
                            + "-D-" + std::to_string(dimension) 
                            + "-N-" + std::to_string(dataset_size) 
                            + "-M-" + std::to_string(M) 
                            + "-EFC-" + std::to_string(ef_construction) 
                            + ".bin";
    if (Datasets::file_exists(index_path)) {
        printf("Loading Index from %s\n", index_path.c_str());
        alg_hnsw = new hnswlib::HierarchicalNSW<float>(space, index_path);
    } else {
        alg_hnsw = new hnswlib::HierarchicalNSW<float>(space, dataset_size, M, ef_construction);

        // initialize and construct the the HNSW index
        printf("Begin constructing HNSW index\n");
        printf(" * M=%d, ef_construction=%d...\n", M, ef_construction);
        tStart = std::chrono::high_resolution_clock::now();
        ParallelFor(0, dataset_size, num_threads, [&](uint row, uint threadId) {
            alg_hnsw->addPoint((void*)(data_pointer + dimension * row), row);
        });
        tEnd = std::chrono::high_resolution_clock::now();
        time_index = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();
        printf(" * Done!\n");
        printf(" * Index Construction Time (s): %.4f\n", time_index);

        // and serialize it
        printf("Saving Index to %s\n", index_path.c_str());
        alg_hnsw->saveIndex(index_path);
    }

    // Develop Recall-Latency curve
    printf("Testing HNSW with recall-latency curve...\n");
    printf("dataset, D, N, T, k, b, num_hops, num_dist, time_search, recall@k\n");

    //  - initialize ef vector
    std::vector<int> beam_size_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt < 64; ttt += 4) 
        beam_size_vec.push_back(ttt);
    for (int ttt = 64; ttt < 128; ttt += 8) 
        beam_size_vec.push_back(ttt);
    for (int ttt = 128; ttt < 256; ttt += 16) 
        beam_size_vec.push_back(ttt);
    for (int ttt = 256; ttt < 512; ttt += 32) 
        beam_size_vec.push_back(ttt);
    for (int ttt = 512; ttt < 1024; ttt += 64) 
        beam_size_vec.push_back(ttt);

    // search for each beam size
    for (int beam_size : beam_size_vec) {
        if (beam_size < k) continue;
        alg_hnsw->setEf(beam_size);
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            alg_hnsw->metric_distance_computations = 0;
            alg_hnsw->metric_hops = 0;

            // perform the search
            std::vector<std::vector<uint>> knn_est(testset_size, std::vector<uint>(k));
            tStart = std::chrono::high_resolution_clock::now();
            {
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;
                    std::priority_queue<std::pair<float, hnswlib::labeltype>> res = alg_hnsw->searchKnn(query_ptr, k); 
                    while (res.size() > k) res.pop();
                    for (int j = k - 1; j >= 0; j--) {
                        knn_est[q][j] = (uint) res.top().second;
                        res.pop();
                    }
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

            // stats
            time_search /= (double)testset_size;
            double ave_hops = (double) alg_hnsw->metric_hops / (double) testset_size;
            double ave_distances = (double) alg_hnsw->metric_distance_computations / (double) testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (uint gt_val : knn_gt[q]) {
                    if (std::find(knn_est[q].begin(), knn_est[q].end(), gt_val) != knn_est[q].end()) {
                        ave_recall += (1.0f);
                    }
                }
            }
            ave_recall /= (double)(testset_size * k);
            if (ave_recall > 0.999) perfect_recall = true;

            // avereage time over some trials after warmup trials
            if (i < test_warmup_trials) continue;
            average_search_time += time_search;
            if (i < test_warmup_trials + test_ave_trials - 1) continue;
            average_search_time /= 3;

            // printf("dataset, D, N, T, k, b, num_hops, num_dist, time_search, recall@k\n");
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%d, ", beam_size);
            printf("%.2f, %.2f, ", ave_hops, ave_distances);
            printf("%.4f, %.3f\n", average_search_time * 1000, ave_recall);
        }

        if (perfect_recall) break;
    }

    delete[] data_pointer;
    delete[] test_pointer;
    printf("Done! Have a good day! :)\n");
    return 0;
}



// Multithreaded executor
// Copied from hnswlib/examples/cpp/example_mt_search.cpp which is copied from
// python_bindings/bindings.cpp (and that itself is copied from nmslib)
// An alternative is using #pragme omp parallel for or any other C++ threading
template<class Function>
inline void ParallelFor(uint start, uint end, uint numThreads, Function fn) {
    if (numThreads <= 0) {
        numThreads = std::thread::hardware_concurrency();
    }

    if (numThreads == 1) {
        for (uint id = start; id < end; id++) {
            fn(id, 0);
        }
    } else {
        std::vector<std::thread> threads;
        std::atomic<uint> current(start);

        // keep track of exceptions in threads
        // https://stackoverflow.com/a/32428427/1713196
        std::exception_ptr lastException = nullptr;
        std::mutex lastExceptMutex;

        for (uint threadId = 0; threadId < numThreads; ++threadId) {
            threads.push_back(std::thread([&, threadId] {
                while (true) {
                    uint id = current.fetch_add(1);

                    if (id >= end) {
                        break;
                    }

                    try {
                        fn(id, threadId);
                    } catch (...) {
                        std::unique_lock<std::mutex> lastExcepLock(lastExceptMutex);
                        lastException = std::current_exception();
                        /*
                         * This will work even when current is the largest value that
                         * size_t can fit, because fetch_add returns the previous value
                         * before the increment (what will result in overflow
                         * and produce 0 instead of current + 1).
                         */
                        current = end;
                        break;
                    }
                }
            }));
        }
        for (auto &thread : threads) {
            thread.join();
        }
        if (lastException) {
            std::rethrow_exception(lastException);
        }
    }
}


void read_fbin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size) {
    printf("Fetching dataset: %s\n", filename.c_str());

    std::ifstream input_file(filename, std::ios::binary);
    if (!input_file.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }

    // Read the dataset size (first 4 bytes, i.e., an int)
    int read_num_vectors;
    input_file.read(reinterpret_cast<char*>(&read_num_vectors), sizeof(int));
    dataset_size = (uint) read_num_vectors;
    printf(" * N = %u\n", dataset_size);

    // Read the dimension (first 4 bytes, i.e., an int)
    int read_dimension;
    input_file.read(reinterpret_cast<char*>(&read_dimension), sizeof(int));
    dimension = (uint) read_dimension;
    printf(" * D = %u\n", dimension);

    // Get the file size to determine how many vectors are in the file
    input_file.seekg(0, std::ios::end);
    size_t file_size = input_file.tellg();
    input_file.seekg(2*sizeof(int), std::ios::beg);  // Go back to just after the dimension
    if (dataset_size != (uint) (file_size) / (dimension * sizeof(float))) {
        throw std::runtime_error("Incorrect num vectors / filesize");
    }

    // Create a container for the vectors
    data_pointer = new float[(size_t) dataset_size * (size_t) dimension];

    // Read all the vectors
    for (size_t i = 0; i < (size_t) dataset_size; ++i) {
        input_file.read(reinterpret_cast<char*>(data_pointer + i*dimension), dimension * sizeof(float));
    }

    input_file.close();
    return;
}
void read_u8bin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size) {
    printf("Fetching dataset: %s\n", filename.c_str());

    std::ifstream input_file(filename, std::ios::binary);
    if (!input_file.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }

    // Read the dataset size (first 4 bytes, i.e., an int)
    int read_num_vectors;
    input_file.read(reinterpret_cast<char*>(&read_num_vectors), sizeof(int));
    dataset_size = (uint) read_num_vectors;
    printf(" * N = %u\n", dataset_size);

    // Read the dimension (first 4 bytes, i.e., an int)
    int read_dimension;
    input_file.read(reinterpret_cast<char*>(&read_dimension), sizeof(int));
    dimension = (uint) read_dimension;
    printf(" * D = %u\n", dimension);

    // Get the file size to determine how many vectors are in the file
    input_file.seekg(0, std::ios::end);
    size_t file_size = input_file.tellg();
    input_file.seekg(2*sizeof(int), std::ios::beg);  // Go back to just after the dimension
    if (dataset_size != (file_size) / (dimension * sizeof(uint8_t))) {
        throw std::runtime_error("Incorrect num vectors / filesize");
    }

    // Create a container for the vectors
    data_pointer = new float[(size_t) dataset_size * (size_t) dimension];

    // Read all the vectors
    std::vector<uint8_t> temp_vec(dimension);
    for (size_t i = 0; i < dataset_size; ++i) {
        input_file.read(reinterpret_cast<char*>(temp_vec.data()), dimension * sizeof(uint8_t));
        for (size_t d = 0; d < dimension; d++) {
            data_pointer[i*dimension + d] = static_cast<float> (temp_vec[d]);
        }
    }

    input_file.close();
    return;
}


std::vector<std::vector<uint>> read_groundtruth(const std::string& filename) {
    printf("Fetching gt file: %s\n", filename.c_str());

    std::ifstream input_file(filename, std::ios::binary);
    if (!input_file.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }

    // Read the dataset size (first 4 bytes, i.e., an int)
    int read_queries;
    input_file.read(reinterpret_cast<char*>(&read_queries), sizeof(int));
    printf(" * T = %u\n", read_queries);

    // Read the dimension (first 4 bytes, i.e., an int)
    int read_k;
    input_file.read(reinterpret_cast<char*>(&read_k), sizeof(int));
    printf(" * k = %u\n", read_k);

    // Get the file size to determine how many vectors are in the file
    input_file.seekg(0, std::ios::end);
    size_t file_size = input_file.tellg();
    input_file.seekg(2*sizeof(int), std::ios::beg);  // Go back to just after the dimension
    size_t ideal_file_size = (size_t) read_queries * (size_t) read_k * (sizeof(float) + sizeof(int)); // both index + distance 
    if (file_size - 2*sizeof(int) != ideal_file_size) {
        std::cout << file_size << " " << ideal_file_size << std::endl;
        throw std::runtime_error("Incorrect num vectors / filesize");
    }

    // Create a container for the vectors
    std::vector<std::vector<uint>> result(read_queries, std::vector<uint>(read_k));

    // Read all the vectors
    std::vector<int> temp_vec(read_k);
    for (int i = 0; i < read_queries; ++i) {
        input_file.read(reinterpret_cast<char*>(temp_vec.data()), read_k * sizeof(int));
        for (size_t d = 0; d < read_k; d++) {
            result[i][d] = (uint) (temp_vec[d]);
        }
    }

    input_file.close();
    return result;
}
