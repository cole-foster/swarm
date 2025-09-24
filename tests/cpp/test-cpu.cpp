///@file test-search.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-09-24
///
///@copyright Copyright (c) 2025
///
/// Test: testing search with the swarm-cpu header file
/// g++ test-cpu.cpp -o t_cpu -O3 -fopenmp

#ifndef DATA_DIR
    #define DATA_DIR "/users/cfoste18/data/cfoste18/ICDE-2025/data/"
#endif
#define CPU_ONLY_
#include <stdio.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "../../utils/utils.hpp"
#include "../../utils/datasets.hpp"
#include "../../include/swarm/cpu/swarm-cpu.hpp"

// dataset params
std::string dataset = "MSSPACEV_1M";
Datasets::Dataset<float>* DS;
size_t testset_size = 1000;
uint k = 1;

// index params
swarm::SwarmCPU* alg;
void load_graph(std::string graph_path, std::vector<std::vector<uint>>& graph);
void run_beam_search();

int main(int argc, char** argv) {
    for (int i = 0; i < argc; i++) printf("%s ", argv[i]);
    printf("\n");

    dataset = "MSSPACEV_1M";
    std::string graph_path = "/users/cfoste18/data/cfoste18/ICDE-2025/data/graph-MSSPACEV_1M-d-64-fixed-hsp.bin";
    uint max_degree = 64;

    // load the dataset
    printf("Loading dataset...\n");
    DS = new Datasets::Dataset<float>(dataset);
    printf(" * dataset=%s\n", DS->dataset.c_str());
    printf(" * metric=%s\n", DS->metric.c_str());
    printf(" * D=%u\n", DS->dimension);
    printf(" * N=%u\n", DS->dataset_size);
    printf(" * T=%u\n", DS->testset_size);
    testset_size = 1000; // DS->testset_size; 

    // init the index
    distances::SpaceInterface<float>* space = new distances::L2Space(DS->dimension);
    alg = new swarm::SwarmCPU(space, DS->dataset_size, max_degree);
    for (uint idx = 0; idx < DS->dataset_size; idx++) {
        alg->add_point((void*)(DS->data_pointer + idx * DS->dimension), idx);
    }

    /* load the graph */
    {
        std::vector<std::vector<uint>> graph;
        if (Utils::fileExists(graph_path)) {
            load_graph(graph_path, graph);
        } else {
            printf(" * graph file not found: %s\n", graph_path.c_str());
            throw std::runtime_error("graph file not found");
        }
        alg->load_graph(graph);
        alg->print_graph_stats();
    }

    // evaluate
    run_beam_search();

    delete alg;
    delete DS;
    return 0;
}

/* load the graph from file, PGL */
void load_graph(std::string graph_path, std::vector<std::vector<uint>>& graph) {
    std::ifstream in(graph_path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open file for read: " + graph_path);

    /* read the header */
    size_t dataset_size;
    size_t graph_stride;
    in.read(reinterpret_cast<char*>(&dataset_size), sizeof(dataset_size));
    in.read(reinterpret_cast<char*>(&graph_stride), sizeof(graph_stride));

    /* initialize the graph */
    size_t max_degree = graph_stride - 1;
    graph.clear();
    graph.resize(dataset_size);

    /* read the graph */
    for (size_t i = 0; i < dataset_size; i++) {

        // find the number of neighbors
        uint num_neighbors;
        in.read((char*)&num_neighbors, sizeof(uint));
        graph[i].resize(num_neighbors);
        in.read((char*)graph[i].data(), num_neighbors*sizeof(uint));
    }

    if (!in) throw std::runtime_error("Error reading from file: " + graph_path);
    return;
}

/* evaluation of beam search */
void run_beam_search() {
    printf("Performance of single beam search\n");
    std::vector<uint> vec_beam_size = {1, 2, 4, 8, 16, 32, 64, 128, 256};

    /* vary the number of searches */
    printf("Dataset, num_queries, k, beam_size, Hops, Distances, Time(ms), Recall@1\n");
    {
        /* vary the beam size */
        for (uint beam_size : vec_beam_size) {
            alg->set_search_params(k, beam_size);

            /* perform the search */
            alg->metrics_hops_ = 0;
            alg->metrics_distance_computations_ = 0;
            double time = 0;
            std::vector<std::vector<std::pair<float, uint>>> est_knn(testset_size);
            size_t batch_size = 1;
            size_t num_batches = 0;
            double ave_batch_time = 0.0f;
            {
                // total time
                auto tStartTotal = std::chrono::high_resolution_clock::now();
                size_t start_id = 0;
                while (start_id < testset_size) {
                    size_t end_id = start_id + batch_size;
                    if (end_id > testset_size) end_id = testset_size;
                    size_t current_batch_size = end_id - start_id;
                    num_batches++;

                    // initialize the batch
                    std::vector<float*> batch_query_pointer(current_batch_size);
                    std::vector<std::vector<std::pair<float, uint>>> batch_query_neighbors(current_batch_size);
                    for (uint qid = 0; qid < current_batch_size; qid++) {
                        uint q = start_id + qid;
                        batch_query_pointer[qid] = DS->test_pointer + q * DS->dimension;
                    }

                    // perform the search
                    auto tStartBatch = std::chrono::high_resolution_clock::now();
                    alg->search(batch_query_pointer, batch_query_neighbors);
                    auto tEndBatch = std::chrono::high_resolution_clock::now();
                    ave_batch_time += std::chrono::duration_cast<std::chrono::duration<double>>(tEndBatch - tStartBatch).count();
                
                    // transfer to the neighbors
                    for (uint qid = 0; qid < current_batch_size; qid++) {
                        uint q = start_id + qid;
                        est_knn[q] = batch_query_neighbors[qid];
                    }
                    start_id = end_id;
                }
                auto tEndTotal = std::chrono::high_resolution_clock::now();
                time = std::chrono::duration_cast<std::chrono::duration<double>>(tEndTotal - tStartTotal).count();
            }
            double ave_hops = (double)alg->metrics_hops_ / (double)testset_size;
            double ave_distances = (double)alg->metrics_distance_computations_ / (double)testset_size;
            ave_batch_time /= (double) num_batches;
            printf("ave_batch_time=%.2f\n", 1000*ave_batch_time);


            // Record recall
            double recall = DS->measure_recall(est_knn, k, false);
            printf("%s, %u, %u, %u, %.2f, %.2f, %.4f, %.5f\n", dataset.c_str(), testset_size, k,
                   beam_size, ave_hops, ave_distances, time * 1000, recall);
            fflush(stdout);
        }
    }
}