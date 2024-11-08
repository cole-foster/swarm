/**
 * @file dev-new.cpp
 * @author Cole Foster
 * @brief
 * @version 0.1
 * @date 2024-08-15
 *
 * Compiling:
 *      $ g++ main-real-1.cpp -o eval -O3 -fopenmp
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

// search parameters
int k = 1;

// graph parameters
std::string graph_path = "";  // use if one is saved
int graph_max_neighbors = 32;

// metrics
std::chrono::high_resolution_clock::time_point tStart, tEnd;
std::chrono::high_resolution_clock::time_point tStart1, tEnd1;

// script!
int num_cores = 0;
int test_warmup_trials = 3;
int test_ave_trials = 3;

void script_one_layer_sequential(int max_num_searches);
void script_one_layer(int max_num_searches);

// main script
int main(int argc, char** argv) {
    for (int i = 0; i < argc; i++) printf("%s ", argv[i]);
    printf("\n");
    CLI::App app{"Locally Monotonic Graph"};

    // dataset parameters
    app.add_option("-d,--dataset", dataset, "dataset");
    app.add_option("-D,--dimension", dimension, "dimension");
    app.add_option("-N,--dataset_size", dataset_size, "Dataset Size");
    app.add_option("-T,--testset_size", testset_size, "Testset Size");

    // graph parameters
    app.add_option("-G,--graph_path", graph_path, "graph_path");
    app.add_option("-M,--max_neighbors", graph_max_neighbors, "max_neighbors");

    // search parameters
    app.add_option("-c,--c", num_cores, "c");
    app.add_option("-k,--k", k, "k");
    int max_num_searches = 32;
    app.add_option("-p,--max_num_searches", max_num_searches, "max_num_searches");
    CLI11_PARSE(app, argc, argv);

    if (graph_path.empty()) return 0;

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

    script_one_layer_sequential(max_num_searches);
    script_one_layer(max_num_searches);

    delete[] data_pointer;
    delete[] test_pointer;
    printf("Done! Have a good day! :)\n");
    return 0;
}


// random starts in parallel
void script_one_layer_sequential(int max_searches) {
    printf("Parallel search from random start nodes\n");
    printf("  * up to %d independent searches\n", max_searches);
    printf("  * on 1 cores (sequential) \n");

    //-------
    //      |
    //      | INITIALIZE BOTTOM LEVEL GRAPH
    //      |
    //-------
    printf(" * Loading bottom-level graph\n");
    GraphHierarchy* GH_10 = new GraphHierarchy(dataset_size, space, graph_max_neighbors);  // just for distances
    for (uint index = 0; index < dataset_size; index++) {
        GH_10->addPoint(data_pointer + index * dimension, index);
    }
    if (Datasets::file_exists(graph_path)) {
        GH_10->loadGraph(graph_path, dimension);
    } else {
        std::runtime_error("Graph does not exist!");
    }

    //-------
    //      |
    //      | GET THE GROUND TRUTH INFO
    //      |
    //-------

    // perform a brute force search
    printf(" * Getting GT neighbors of queries\n");
    std::vector<std::vector<std::pair<float, uint>>> knn_gt(testset_size);
#pragma omp parallel for
    for (uint q = 0; q < testset_size; q++) {
        float* query_ptr = test_pointer + q * dimension;
        knn_gt[q] = GH_10->search_bruteForce_closest(query_ptr, k);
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
    for (size_t p = 0; p < 256; p++) {
        start_nodes.push_back(distrib_gen(gen));
    }

    // testing queries as members of the dataset
    printf("|> Perform Search [not in dataset]\n");
    printf("dataset, D, N, T, k, n, p, time_search, recall@%d\n",k);

    // define num search parameters
    std::vector<int> search_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt < 64; ttt += 4) 
        search_vec.push_back(ttt);
    for (int ttt = 64; ttt < 128; ttt += 8) 
        search_vec.push_back(ttt);
    for (int ttt = 128; ttt <= 256; ttt += 16) 
        search_vec.push_back(ttt);
    for (int num_searches : search_vec) {

        // perform many runs
        double ave_time = 0;
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average

            // time this
            std::vector<std::vector<std::pair<float, uint>>> knn_est(testset_size);
            std::vector<std::vector<std::pair<float, uint>>> temp_est(num_searches);
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;

                    // each thread first locates its own observer
                    std::priority_queue<std::pair<float, uint>> PQ;
                    for (int p = 0; p < num_searches; p++) {
                        GH_10->search_graph_greedy_update(query_ptr, start_nodes[p], k, PQ);
                    }

                    // convert to vec, closest first
                    knn_est[q].resize(k);
                    for (int itk = k - 1; itk >= 0; itk--) {
                        knn_est[q][itk] = PQ.top();
                        PQ.pop();
                    }
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();
            time_search /= (double)testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (int itk1 = 0; itk1 < k; itk1++) { // iterate through gt neighbors
                    uint gt_val = knn_gt[q][itk1].second;
                    for (int itk2 = 0; itk2 < k; itk2++) { // iterate through est 
                        uint est_val = knn_est[q][itk2].second;
                        if (gt_val == est_val) {
                            ave_recall += (1.0f);
                        }
                    }
                }
            }
            ave_recall /= (double)(testset_size * k);

            // avereage time over some trials after warmup trials
            if (i < test_warmup_trials) continue;
            ave_time += time_search;
            if (i < test_warmup_trials + test_ave_trials - 1) continue;
            ave_time /= 3;

            // printf("dataset, D, N, T, k, n, p, time_search, recall@%d\n",k);
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%d, %d, ", num_cores, num_searches);
            printf("%.4f, %.3f\n", ave_time * 1000, ave_recall);
        }
    }

    delete GH_10;
}


// random starts in parallel
void script_one_layer(int max_searches) {
    printf("Parallel search from random start nodes\n");
    printf("  * up to %d independent searches\n", max_searches);

    if (num_cores < 1)
        num_cores = omp_get_max_threads();
    printf("  * on total cores: %d\n", num_cores);

    //-------
    //      |
    //      | INITIALIZE BOTTOM LEVEL GRAPH
    //      |
    //-------
    printf(" * Loading bottom-level graph\n");
    GraphHierarchy* GH_10 = new GraphHierarchy(dataset_size, space, graph_max_neighbors);  // just for distances
    for (uint index = 0; index < dataset_size; index++) {
        GH_10->addPoint(data_pointer + index * dimension, index);
    }
    if (Datasets::file_exists(graph_path)) {
        GH_10->loadGraph(graph_path, dimension);
    } else {
        std::runtime_error("Graph does not exist!");
    }

    //-------
    //      |
    //      | GET THE GROUND TRUTH INFO
    //      |
    //-------

    // perform a brute force search
    printf(" * Getting GT neighbors of queries\n");
    std::vector<std::vector<std::pair<float, uint>>> knn_gt(testset_size);
#pragma omp parallel for
    for (uint q = 0; q < testset_size; q++) {
        float* query_ptr = test_pointer + q * dimension;
        knn_gt[q] = GH_10->search_bruteForce_closest(query_ptr, k);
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
    for (size_t p = 0; p < 256; p++) {
        start_nodes.push_back(distrib_gen(gen));
    }

    // testing queries as members of the dataset
    printf("|> Perform Search [not in dataset]\n");
    printf("dataset, D, N, T, k, n, p, time_search, recall@%d\n",k);

    // define num search parameters
    std::vector<int> search_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt < 64; ttt += 4) 
        search_vec.push_back(ttt);
    for (int ttt = 64; ttt < 128; ttt += 8) 
        search_vec.push_back(ttt);
    for (int ttt = 128; ttt <= 256; ttt += 16) 
        search_vec.push_back(ttt);
    for (int num_searches : search_vec) {
        int num_threads_to_run = num_searches;
        if (num_threads_to_run > num_cores) num_threads_to_run = num_cores;

        double ave_time = 0;
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average

            // time this
            std::vector<std::vector<std::pair<float, uint>>> knn_est(testset_size);
            std::vector<std::vector<std::pair<float, uint>>> temp_est(num_searches);
            tStart = std::chrono::high_resolution_clock::now();
            #pragma omp parallel num_threads(num_threads_to_run)
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;

                    // each thread first locates its own observer
                    #pragma omp for
                    for (int p = 0; p < num_searches; p++) {
                        temp_est[p] = GH_10->search_graph_greedy(query_ptr, start_nodes[p], k);
                    }
                        
                    // merge all results
                    // #pragma omp barrier
                    #pragma omp single
                    {
                        // fill pq with each answer
                        std::priority_queue<std::pair<float, uint>> PQ;
                        for (int p = 0; p < num_searches; p++) {
                            for (auto res : temp_est[p]) {
                                if (PQ.size() < k || res.first <= PQ.top().first) {
                                    PQ.emplace(res);
                                    if (PQ.size() > k) PQ.pop();
                                }
                            }
                        }
                        // convert to vec, closest first
                        knn_est[q].resize(k);
                        for (int itk = k - 1; itk >= 0; itk--) {
                            knn_est[q][itk] = PQ.top();
                            PQ.pop();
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
                for (int itk1 = 0; itk1 < k; itk1++) { // iterate through gt neighbors
                    uint gt_val = knn_gt[q][itk1].second;
                    for (int itk2 = 0; itk2 < k; itk2++) { // iterate through est 
                        uint est_val = knn_est[q][itk2].second;
                        if (gt_val == est_val) {
                            ave_recall += (1.0f);
                        }
                    }
                }
            }
            ave_recall /= (double)(testset_size * k);

            // avereage time over some trials after warmup trials
            if (i < test_warmup_trials) continue;
            ave_time += time_search;
            if (i < test_warmup_trials + test_ave_trials - 1) continue;
            ave_time /= 3;

            // printf("dataset, D, N, T, k, n, p, time_search, recall@%d\n",k);
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%d, %d, ", num_cores, num_searches);
            printf("%.4f, %.3f\n", ave_time * 1000, ave_recall);
        }
    }

    delete GH_10;
}
