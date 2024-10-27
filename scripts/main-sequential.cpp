/**
 * @file dev-new.cpp
 * @author Cole Foster
 * @brief
 * @version 0.1
 * @date 2024-08-15
 *
 * Compiling:
 *      $ g++ evaluate.cpp -o eval -O3 -fopenmp
 *
 * Running:
 *      $ ./eval
 *
 */
#include "../utils/CLI11.hpp"
#include "../utils/datasets.hpp"
#include "GraphHierarchy/graph-hierarchy-edits.hpp"
#include "observation-map.hpp"

// dataset parameters
std::string dataset = "uniform";
std::string metric;
distances::SpaceInterface<float>* space;
uint dimension = 16;
uint dataset_size = 0;
uint testset_size = 1000;
float* data_pointer;
float* test_pointer;
int const k = 1;

// hierarchy parameters
int num_maps = 1;
int scaling = 10;
int num_threads = 1;

// initializaitons
std::chrono::high_resolution_clock::time_point tStart, tEnd;
std::chrono::high_resolution_clock::time_point tStart1, tEnd1;

// script!
void script_beam(std::string graph_path, int max_neighbors);
void script_greedy_search(std::string graph_path, int max_neighbors);

// main script
int main(int argc, char** argv) {
    for (int i = 0; i < argc; i++) printf("%s ", argv[i]);
    printf("\n");
    CLI::App app{""};

    // dataset parameters
    app.add_option("-d,--dataset", dataset, "dataset");
    app.add_option("-D,--dimension", dimension, "dimension");
    app.add_option("-N,--dataset_size", dataset_size, "Dataset Size");
    app.add_option("-T,--testset_size", testset_size, "Testset Size");

    // test parameters
    int script_option = 1;
    app.add_option("-o,--script_option", script_option, "script_option");
    app.add_option("-L,--num_maps", num_maps, "num_maps");
    app.add_option("-s,--scaling", scaling, "scaling");

    // graph parameters
    std::string graph_path = "";  // use if one is saved
    app.add_option("-G,--graph_path", graph_path, "graph_path");
    int max_neighbors = 32;
    app.add_option("-M,--max_neighbors", max_neighbors, "max_neighbors");

    // search params
    app.add_option("-n,--num_threads", num_threads, "num_threads");

    CLI11_PARSE(app, argc, argv);

    // - get dataset
    Datasets::fetch_dataset(dataset, data_pointer, test_pointer, dimension, dataset_size, testset_size, metric);
    printf("Dataset: %s, D=%u, N=%u, T=%u\n", dataset.c_str(), dimension, dataset_size, testset_size);
    if (metric == "euclidean") {
        space = new distances::L2Space(dimension);
    } else if (metric == "innerproduct") {
        space = new distances::InnerProductSpace(dimension);
    } else if (metric == "cosine") {
        // Datasets::normalize_dataset(data_pointer, dimension, dataset_size);
        // Datasets::normalize_dataset(test_pointer, dimension, testset_size);
        space = new distances::InnerProductSpace(dimension);
    }


    script_beam(graph_path, max_neighbors);
    script_greedy_search(graph_path, max_neighbors);


    delete[] test_pointer;
    printf("Done! Have a good day! :)\n");
    return 0;
}



// random starts in parallel
void script_beam(std::string graph_path, int max_neighbors) {
    printf("Beam Search...\n");

    //-------
    //      |
    //      | INITIALIZE BOTTOM LEVEL GRAPH
    //      |
    //-------
    printf(" * Loading bottom-level graph\n");
    GraphHierarchy* GH_10 = new GraphHierarchy(dataset_size, space, max_neighbors);  // just for distances
    for (uint index = 0; index < dataset_size; index++) {
        GH_10->addPoint(data_pointer + index * dimension, index);
    }
    if (Datasets::file_exists(graph_path)) {
        GH_10->loadGraph(graph_path, dimension);
    } else {
        std::runtime_error("Graph does not exist!");
    }
    // delete[] data_pointer;

    //-------
    //      |
    //      | GET THE GROUND TRUTH INFO
    //      |
    //-------

    // perform a brute force search
    printf(" * Getting GT neighbors of queries\n");
    std::vector<std::pair<float, uint>> knn_groundTruth(testset_size);
#pragma omp parallel for
    for (uint q = 0; q < testset_size; q++) {
        float* query_ptr = test_pointer + q * dimension;
        knn_groundTruth[q] = GH_10->search_brute_force1(query_ptr);
    }

    //-------
    //      |
    //      | PERFORM SEARCH FROM A VARYING NUMBER OF OBSERVERS
    //      |
    //-------

    // fixed start ndoes
    std::vector<uint> start_nodes{};
    std::mt19937 gen(7);
    std::uniform_int_distribution<uint> distrib_gen(0, dataset_size-1);
    for (size_t i = 0; i < num_threads; i++) {
        start_nodes.push_back(distrib_gen(gen));
    }

    // testing queries as members of the dataset
    printf("|> Perform Search [not in dataset]\n");
    printf("dataset, D, N, T, k, b, s, time_search, recall@1\n");
    std::vector<int> beam_size_vec = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 72, 84, 100, 128, 200, 256};
    for (int beam_size : beam_size_vec) {
        GH_10->search_beam_size_ = beam_size;
        double ave_time = 0;

        for (int i = 0; i < 6; i++) {

            // time this
            std::vector<std::pair<float, uint>> knn_est(testset_size);
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;
                    knn_est[q] = GH_10->search_graph_beam(query_ptr, start_nodes[0]);
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();
            time_search /= (double)testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                if (knn_groundTruth[q].second == knn_est[q].second) {
                    ave_recall += (1.0f);
                }
            }
            ave_recall /= (double)(testset_size * k);

            // printf("dataset, D, N, T, k, L, s, time_search, recall@1\n");
            if (i < 3) continue;
            ave_time += time_search;
            if (i < 5) continue;
            ave_time /= 3;
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%u, %d, ", beam_size, scaling);
            printf("%.4f, %.3f\n", time_search * 1000, ave_recall);
        }
    }

    delete GH_10;
}


// random starts in parallel
void script_greedy_search(std::string graph_path, int max_neighbors) {
    printf("Multi greedy search...\n");

    //-------
    //      |
    //      | INITIALIZE BOTTOM LEVEL GRAPH
    //      |
    //-------
    printf(" * Loading bottom-level graph\n");
    GraphHierarchy* GH_10 = new GraphHierarchy(dataset_size, space, max_neighbors);  // just for distances
    for (uint index = 0; index < dataset_size; index++) {
        GH_10->addPoint(data_pointer + index * dimension, index);
    }
    if (Datasets::file_exists(graph_path)) {
        GH_10->loadGraph(graph_path, dimension);
    } else {
        std::runtime_error("Graph does not exist!");
    }
    // delete[] data_pointer;

    //-------
    //      |
    //      | GET THE GROUND TRUTH INFO
    //      |
    //-------

    // perform a brute force search
    printf(" * Getting GT neighbors of queries\n");
    std::vector<std::pair<float, uint>> knn_groundTruth(testset_size);
#pragma omp parallel for
    for (uint q = 0; q < testset_size; q++) {
        float* query_ptr = test_pointer + q * dimension;
        knn_groundTruth[q] = GH_10->search_brute_force1(query_ptr);
    }

    //-------
    //      |
    //      | PERFORM SEARCH FROM A VARYING NUMBER OF OBSERVERS
    //      |
    //-------

    // fixed start ndoes
    std::vector<uint> start_nodes{};
    std::mt19937 gen(7);
    std::uniform_int_distribution<uint> distrib_gen(0, dataset_size-1);
    for (size_t i = 0; i < num_threads; i++) {
        start_nodes.push_back(distrib_gen(gen));
    }

    // testing queries as members of the dataset
    printf("|> Perform Search [not in dataset]\n");
    printf("dataset, D, N, T, k, L, s, time_search, recall@1\n");
    for (num_maps = 1; num_maps <= num_threads; num_maps *= 2) {
        double ave_time = 0;

        for (int i = 0; i < 6; i++) {
            GH_10->search_beam_size_ = 1;
            GH_10->search_max_neighbors_ = max_neighbors;
            GH_10->search_max_dist_count = 100;

            // time this
            std::vector<std::pair<float, uint>> knn_est(testset_size);
            std::vector<std::pair<float, uint>> temp_est(num_maps);
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;

                    // each thread first locates its own observer
                    for (int ell = 0; ell < num_maps; ell++) {
                        temp_est[ell] = GH_10->search_graph_greedy(query_ptr, start_nodes[ell]);
                    }
                    {
                        knn_est[q] = temp_est[0];
                        for (int l = 1; l < num_maps; l++) {
                            if (temp_est[l].first < knn_est[q].first) knn_est[q] = temp_est[l];
                        }
                    }
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();
            time_search /= (double)testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                if (knn_groundTruth[q].second == knn_est[q].second) {
                    ave_recall += (1.0f);
                }
            }
            ave_recall /= (double)(testset_size * k);

            // printf("dataset, D, N, T, k, L, s, time_search, recall@1\n");
            if (i < 3) continue;
            ave_time += time_search;
            if (i < 5) continue;
            ave_time /= 3;
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%u, %d, ", num_maps, scaling);
            printf("%.4f, %.3f\n", time_search * 1000, ave_recall);
        }
    }

    delete GH_10;
}
