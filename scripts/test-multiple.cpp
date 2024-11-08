/**
 * @file test-multiple.cpp
 * @author Cole Foster 
 * @brief 
 * @version 0.1
 * @date 2024-10-28
 * 
 * Compiling:
 *      $ g++ test-multiple.cpp -o bin_mulitple -O3 -fopenmp -march=native
 * 
 * Process:
 *  - Use the bottom-layer HNSW graph, as given
 *  - Collect judiciously chosen start nodes in advance:
 *      - Beam search: get one start node from each query by the HNSW approach
 *      - Multiple greedy searches: get multiple start nodes for each query by the SA-Tree
 *  - Compare the recall (x) vs. distances (y) for beam search (parameter b) and multiple greedy searches (parameter p)
 */
#include "../utils/CLI11.hpp"
#include "../utils/datasets.hpp"
#include "../src/graph-hierarchy.hpp"
#include "../src/sa-tree.hpp"

// dataset parameters
std::string dataset = "";
distances::SpaceInterface<float>* space;
uint dimension;
uint dataset_size;
uint testset_size;
float* data_pointer;
float* test_pointer;
std::vector<std::vector<uint>> knn_gt; 

// test params!
size_t k = 1;
int test_warmup_trials = 0; // 3
int test_ave_trials = 1; // 3

// initializaitons
std::chrono::high_resolution_clock::time_point tStart, tEnd;

void script_beam_random(GraphHierarchy* alg);
void script_multiple_random(GraphHierarchy* alg);
void script_beam_best(GraphHierarchy* alg, int scaling);
void script_multiple_best(GraphHierarchy* alg, int scaling);
void script_multiple_satree(GraphHierarchy* alg, int scaling);
// void script_multiple(GraphHierarchy::GraphHierarchy* alg, int scaling);

// main script
int main(int argc, char** argv) {
    for (int i = 0; i < argc; i++)
        printf("%s ", argv[i]);
    printf("\n");
    CLI::App app{"Multiple greedy searches vs. beam search on graph hierarchy"};

    // dataset
    app.add_option("-d,--dataset", dataset, "dataset");

    // graph 
    std::string graph_path;
    app.add_option("-G,--graph_path", graph_path, "graph_path");
    int max_neighbors = 64;
    app.add_option("-M,--max_neighbors", max_neighbors, "max_neighbors");

    // sa tree params
    int scaling = 0;
    app.add_option("-s,--scaling", scaling, "scaling");

    // search params
    app.add_option("-k,--k", k, "k");
    CLI11_PARSE(app, argc, argv);

    if (dataset == "sift") {
        // input 0 below to get all k gt 
        Datasets::SIFT10M(data_pointer, dimension, dataset_size, test_pointer, testset_size, knn_gt, k);
        space = new distances::L2Space(dimension);
        
    } else if (dataset == "deep") {
        // input 0 below to get all k gt 
        Datasets::DEEP10M(data_pointer, dimension, dataset_size, test_pointer, testset_size, knn_gt, k);
        space = new distances::L2Space(dimension);
    } else if (dataset == "glove") {
        // input 0 below to get all k gt 
        Datasets::glove(data_pointer, dimension, dataset_size, test_pointer, testset_size, knn_gt, k);
        space = new distances::InnerProductSpace(dimension);

        // need to normalize
        for (uint i = 0; i < dataset_size; i++) {
            float norm = 0;
            for (uint d = 0; d < dimension; d++) {
                norm += (data_pointer[i*dimension+d] * data_pointer[i*dimension+d]);
            }
            norm = std::sqrt(norm);
            for (uint d = 0; d < dimension; d++) {
                data_pointer[i*dimension+d] /= norm;
            }
        }
        for (uint i = 0; i < testset_size; i++) {
            float norm = 0;
            for (uint d = 0; d < dimension; d++) {
                norm += (test_pointer[i*dimension+d] * test_pointer[i*dimension+d]);
            }
            norm = std::sqrt(norm);
            for (uint d = 0; d < dimension; d++) {
                test_pointer[i*dimension+d] /= norm;
            }
        }
    }

    // load the hnsw index
    GraphHierarchy* alg;
    if (Datasets::file_exists(graph_path)) {
        alg = new GraphHierarchy(dataset_size, space, max_neighbors); // just for distances
        for (uint index = 0; index < dataset_size; index++) {
            alg->addPoint(data_pointer + index*dimension, index);
        }
        printf("Loading Index from %s\n", graph_path.c_str());
        alg->loadGraph(graph_path, dimension);
    } else {
        printf("graph not found\n");
        delete space;
        delete[] data_pointer;
        delete[] test_pointer;
        return 0;
    }

    // script_beam_random(alg);
    // script_multiple_random(alg);
    script_beam_best(alg, scaling);
    script_multiple_best(alg, scaling);
    // script_multiple_satree(alg, scaling);
    // // script_hnsw(alg_hnsw);
    // // script_beam(alg_hnsw);

    // // script_multiple_random(alg_hnsw);
    // // script_multiple(alg_hnsw, scaling);
    // script_multiple_best(alg_hnsw, scaling);
    

    // all done!
    delete alg;
    delete space;
    delete[] data_pointer;
    delete[] test_pointer;
    printf("Done! Have a good day! :)\n");
    return 0;
}


/*
                        RANDOM START NODES
*/


void script_beam_random(GraphHierarchy* alg) {
    printf("Test: Beam Search from single random start node...\n");

    // define the start node for each query
    printf(" * defining start nodes: random...\n");
    std::mt19937 gen(7);
    std::uniform_int_distribution<uint> distrib_gen(0, dataset_size-1);
    uint start_node = distrib_gen(gen);

    // define the vector of beam sizes
    std::vector<int> beam_size_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt <= 64; ttt += 4) 
        beam_size_vec.push_back(ttt);
    // for (int ttt = 64; ttt < 128; ttt += 8) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 256; ttt += 16) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 512; ttt += 32) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 512; ttt <= 1024; ttt += 64) 
    //     beam_size_vec.push_back(ttt);

    // testing queries as members of the dataset
    printf("|> Perform Beam Search \n");
    printf("dataset, D, N, T, k, start_dist (^2), b, num_hops, num_dist, time_search, recall@k\n");
    for (int beam_size : beam_size_vec) {
        alg->search_beam_size_ = beam_size;
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            alg->metric_starting_distance_ = 0;
            alg->metric_numHops_ = 0;
            alg->metric_distanceCount_ = 0;

            std::vector<std::vector<uint>> knn_est(testset_size, std::vector<uint>(k));
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;
                    knn_est[q] = alg->beam_search_start(query_ptr, start_node, k);
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

            // stats
            double ave_start = (double) alg->metric_starting_distance_ / (double) testset_size;
            double ave_hops = (double) alg->metric_numHops_ / (double) testset_size;
            double ave_distances = (double) alg->metric_distanceCount_ / (double) testset_size;
            time_search /= (double)testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (size_t itk = 0; itk < k; itk++) {
                    uint gt_val = knn_gt[q][itk];
                    if (std::find(knn_est[q].begin(), knn_est[q].end(), gt_val) != knn_est[q].end()) {
                        ave_recall += (1.0f);
                    }
                }
            }
            ave_recall /= (double)(testset_size * k);
            if (ave_recall > 0.9999) perfect_recall = true;

            // avereage time over some trials after warmup trials
            if (i < test_warmup_trials) continue;
            average_search_time += time_search;
            if (i < test_warmup_trials + test_ave_trials - 1) continue;
            average_search_time /= test_ave_trials;

            // printf("dataset, D, N, T, k, start_dist (^2), b, num_hops, num_dist, time_search, recall@k\n");
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%.4f, %d, ", ave_start, beam_size);
            printf("%.2f, %.2f, ", ave_hops, ave_distances);
            printf("%.4f, %.4f\n", average_search_time * 1000, ave_recall);
        }

        if (perfect_recall) break;
    }
    return;
}

void script_multiple_random(GraphHierarchy* alg) {
    printf("Test: Greedy Search from multiple random start nodes...\n");

    // define the start node for each query
    printf(" * defining start nodes: random...\n");
    std::mt19937 gen(7);
    std::uniform_int_distribution<uint> distrib_gen(0, dataset_size-1);
    std::vector<uint> start_nodes(1024);
    for (int p = 0; p < 1024; p++) {
        start_nodes[p] = distrib_gen(gen);
    }

    // define the vector of beam sizes
    std::vector<int> num_starts_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt <= 64; ttt += 4) 
        num_starts_vec.push_back(ttt);
    // for (int ttt = 64; ttt < 128; ttt += 8) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 256; ttt += 16) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 512; ttt += 32) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 512; ttt <= 1024; ttt += 64) 
    //     beam_size_vec.push_back(ttt);

    // testing queries as members of the dataset
    printf("|> Perform Beam Search \n");
    printf("dataset, D, N, T, k, start_dist (^2), p, num_hops, num_dist, time_search, recall@k\n");
    for (int num_starts : num_starts_vec) {
        alg->search_beam_size_ = 1;
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            alg->metric_starting_distance_ = 0;
            alg->metric_numHops_ = 0;
            alg->metric_distanceCount_ = 0;

            std::vector<std::vector<uint>> knn_est(testset_size, std::vector<uint>(k));
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;
                    knn_est[q] = alg->multiple_greedy_searches(query_ptr, k, start_nodes, num_starts);
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

            // stats
            double ave_start = (double) alg->metric_starting_distance_ / (double) (testset_size*num_starts);
            double ave_hops = (double) alg->metric_numHops_ / (double) testset_size;
            double ave_distances = (double) alg->metric_distanceCount_ / (double) testset_size;
            time_search /= (double)testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (size_t itk = 0; itk < k; itk++) {
                    uint gt_val = knn_gt[q][itk];
                    if (std::find(knn_est[q].begin(), knn_est[q].end(), gt_val) != knn_est[q].end()) {
                        ave_recall += (1.0f);
                    }
                }
            }
            ave_recall /= (double)(testset_size * k);
            if (ave_recall > 0.9999) perfect_recall = true;

            // avereage time over some trials after warmup trials
            if (i < test_warmup_trials) continue;
            average_search_time += time_search;
            if (i < test_warmup_trials + test_ave_trials - 1) continue;
            average_search_time /= test_ave_trials;

            // printf("dataset, D, N, T, k, start_dist (^2), b, num_hops, num_dist, time_search, recall@k\n");
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%.4f, %d, ", ave_start, num_starts);
            printf("%.2f, %.2f, ", ave_hops, ave_distances);
            printf("%.4f, %.4f\n", average_search_time * 1000, ave_recall);
        }

        if (perfect_recall) break;
    }
    return;
}



/*
                        BEST START NODES --- SA-TREE
*/

void script_beam_best(GraphHierarchy* alg, int scaling) {
    printf("Test: Beam Search from single random start node...\n");

    // define the start node for each query
    printf(" * defining start nodes: best...\n");
    std::vector<uint> start_nodes(testset_size);
    {
        // build the distinct sa-tree
        SATree::SATree* SAT = new SATree::SATree(data_pointer, dimension, dataset_size, space);
        SAT->random_seed_ = 0;
        SAT->verbose_ = false;
        SAT->build_sample(scaling);

        // get start nodes for each query in the sa-tree
        #pragma omp parallel for
        for (uint q = 0; q < testset_size; q++) {
            float* query_ptr = test_pointer + q * dimension;
            start_nodes[q] = SAT->search_bruteforce(query_ptr);
        }

        delete SAT;
    }

    // define the vector of beam sizes
    std::vector<int> beam_size_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt <= 64; ttt += 4) 
        beam_size_vec.push_back(ttt);
    // for (int ttt = 64; ttt < 128; ttt += 8) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 256; ttt += 16) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 512; ttt += 32) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 512; ttt <= 1024; ttt += 64) 
    //     beam_size_vec.push_back(ttt);

    // testing queries as members of the dataset
    printf("|> Perform Beam Search \n");
    printf("dataset, D, N, T, k, start_dist (^2), b, num_hops, num_dist, time_search, recall@k\n");
    for (int beam_size : beam_size_vec) {
        alg->search_beam_size_ = beam_size;
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            alg->metric_starting_distance_ = 0;
            alg->metric_numHops_ = 0;
            alg->metric_distanceCount_ = 0;

            std::vector<std::vector<uint>> knn_est(testset_size, std::vector<uint>(k));
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;
                    knn_est[q] = alg->beam_search_start(query_ptr, start_nodes[q], k);
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

            // stats
            double ave_start = (double) alg->metric_starting_distance_ / (double) testset_size;
            double ave_hops = (double) alg->metric_numHops_ / (double) testset_size;
            double ave_distances = (double) alg->metric_distanceCount_ / (double) testset_size;
            time_search /= (double)testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (size_t itk = 0; itk < k; itk++) {
                    uint gt_val = knn_gt[q][itk];
                    if (std::find(knn_est[q].begin(), knn_est[q].end(), gt_val) != knn_est[q].end()) {
                        ave_recall += (1.0f);
                    }
                }
            }
            ave_recall /= (double)(testset_size * k);
            if (ave_recall > 0.9999) perfect_recall = true;

            // avereage time over some trials after warmup trials
            if (i < test_warmup_trials) continue;
            average_search_time += time_search;
            if (i < test_warmup_trials + test_ave_trials - 1) continue;
            average_search_time /= test_ave_trials;

            // printf("dataset, D, N, T, k, start_dist (^2), b, num_hops, num_dist, time_search, recall@k\n");
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%.4f, %d, ", ave_start, beam_size);
            printf("%.2f, %.2f, ", ave_hops, ave_distances);
            printf("%.4f, %.4f\n", average_search_time * 1000, ave_recall);
        }

        if (perfect_recall) break;
    }
    return;
}




void script_multiple_best(GraphHierarchy* alg, int scaling) {
    printf("Test: Greedy Search from multiple random start nodes...\n");

    // define the start node for each query
    printf(" * defining many start nodes: best...\n");
    int total_start_nodes = 64;
    std::vector<std::vector<uint>> start_nodes(testset_size, std::vector<uint>(total_start_nodes));
    // creating sa-trees in parallel and 
    printf(" * defining start nodes: SA-Trees...\n");
    for (int p = 0; p < total_start_nodes; p++) {

        // build the distinct sa-tree
        SATree::SATree* SAT = new SATree::SATree(data_pointer, dimension, dataset_size, space);
        SAT->random_seed_ = p*3;
        SAT->verbose_ = false;
        SAT->build_sample(scaling);

        // get start nodes for each query in the sa-tree
        #pragma omp parallel for
        for (uint q = 0; q < testset_size; q++) {
            float* query_ptr = test_pointer + q * dimension;
            start_nodes[q][p] = SAT->search_bruteforce(query_ptr);
        }

        delete SAT;
    }

    // define the vector of beam sizes
    std::vector<int> num_starts_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt <= 64; ttt += 4) 
        num_starts_vec.push_back(ttt);
    // for (int ttt = 64; ttt < 128; ttt += 8) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 256; ttt += 16) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 512; ttt += 32) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 512; ttt <= 1024; ttt += 64) 
    //     beam_size_vec.push_back(ttt);

    // testing queries as members of the dataset
    printf("|> Perform Beam Search \n");
    printf("dataset, D, N, T, k, start_dist (^2), p, num_hops, num_dist, time_search, recall@k\n");
    for (int num_starts : num_starts_vec) {
        alg->search_beam_size_ = 1;
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            alg->metric_starting_distance_ = 0;
            alg->metric_numHops_ = 0;
            alg->metric_distanceCount_ = 0;

            std::vector<std::vector<uint>> knn_est(testset_size, std::vector<uint>(k));
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;
                    knn_est[q] = alg->multiple_greedy_searches(query_ptr, k, start_nodes[q], num_starts);
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

            // stats
            double ave_start = (double) alg->metric_starting_distance_ / (double) (testset_size*num_starts);
            double ave_hops = (double) alg->metric_numHops_ / (double) testset_size;
            double ave_distances = (double) alg->metric_distanceCount_ / (double) testset_size;
            time_search /= (double)testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (size_t itk = 0; itk < k; itk++) {
                    uint gt_val = knn_gt[q][itk];
                    if (std::find(knn_est[q].begin(), knn_est[q].end(), gt_val) != knn_est[q].end()) {
                        ave_recall += (1.0f);
                    }
                }
            }
            ave_recall /= (double)(testset_size * k);
            if (ave_recall > 0.9999) perfect_recall = true;

            // avereage time over some trials after warmup trials
            if (i < test_warmup_trials) continue;
            average_search_time += time_search;
            if (i < test_warmup_trials + test_ave_trials - 1) continue;
            average_search_time /= test_ave_trials;

            // printf("dataset, D, N, T, k, start_dist (^2), b, num_hops, num_dist, time_search, recall@k\n");
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%.4f, %d, ", ave_start, num_starts);
            printf("%.2f, %.2f, ", ave_hops, ave_distances);
            printf("%.4f, %.4f\n", average_search_time * 1000, ave_recall);
        }

        if (perfect_recall) break;
    }
    return;
}


void script_multiple_satree(GraphHierarchy* alg, int scaling) {
    printf("Test: Greedy Search from multiple sa-tree start nodes...\n");

    // define the start node for each query
    printf(" * defining many start nodes: best...\n");
    int total_start_nodes = 128;
    std::vector<std::vector<uint>> start_nodes(testset_size, std::vector<uint>(total_start_nodes));
    // creating sa-trees in parallel and 
    printf(" * defining start nodes: SA-Trees...\n");
    #pragma omp parallel for
    for (int p = 0; p < total_start_nodes; p++) {

        // build the distinct sa-tree
        SATree::SATree* SAT = new SATree::SATree(data_pointer, dimension, dataset_size, space);
        SAT->random_seed_ = p*3;
        SAT->verbose_ = false;
        SAT->build(scaling);

        // get start nodes for each query in the sa-tree
        for (uint q = 0; q < testset_size; q++) {
            float* query_ptr = test_pointer + q * dimension;
            start_nodes[q][p] = SAT->search(query_ptr);
        }

        delete SAT;
    }

    // define the vector of beam sizes
    std::vector<int> num_starts_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt < 64; ttt += 4) 
        num_starts_vec.push_back(ttt);
    for (int ttt = 64; ttt <= 128; ttt += 8) 
        num_starts_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 256; ttt += 16) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 128; ttt < 512; ttt += 32) 
    //     beam_size_vec.push_back(ttt);
    // for (int ttt = 512; ttt <= 1024; ttt += 64) 
    //     beam_size_vec.push_back(ttt);

    // testing queries as members of the dataset
    printf("|> Perform Beam Search \n");
    printf("dataset, D, N, T, k, start_dist (^2), p, num_hops, num_dist, time_search, recall@k\n");
    for (int num_starts : num_starts_vec) {
        alg->search_beam_size_ = 1;
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            alg->metric_starting_distance_ = 0;
            alg->metric_numHops_ = 0;
            alg->metric_distanceCount_ = 0;

            std::vector<std::vector<uint>> knn_est(testset_size, std::vector<uint>(k));
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;
                    knn_est[q] = alg->multiple_greedy_searches(query_ptr, k, start_nodes[q], num_starts);
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

            // stats
            double ave_start = (double) alg->metric_starting_distance_ / (double) (testset_size*num_starts);
            double ave_hops = (double) alg->metric_numHops_ / (double) testset_size;
            double ave_distances = (double) alg->metric_distanceCount_ / (double) testset_size;
            time_search /= (double)testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (size_t itk = 0; itk < k; itk++) {
                    uint gt_val = knn_gt[q][itk];
                    if (std::find(knn_est[q].begin(), knn_est[q].end(), gt_val) != knn_est[q].end()) {
                        ave_recall += (1.0f);
                    }
                }
            }
            ave_recall /= (double)(testset_size * k);
            if (ave_recall > 0.9999) perfect_recall = true;

            // avereage time over some trials after warmup trials
            if (i < test_warmup_trials) continue;
            average_search_time += time_search;
            if (i < test_warmup_trials + test_ave_trials - 1) continue;
            average_search_time /= test_ave_trials;

            // printf("dataset, D, N, T, k, start_dist (^2), b, num_hops, num_dist, time_search, recall@k\n");
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%.4f, %d, ", ave_start, num_starts);
            printf("%.2f, %.2f, ", ave_hops, ave_distances);
            printf("%.4f, %.4f\n", average_search_time * 1000, ave_recall);
        }

        if (perfect_recall) break;
    }
    return;
}




// void script_multiple_best(GraphHierarchy* alg, int scaling) {
//     printf("Test: Greedy Search from multiple best start nodes...\n");
//     printf("Test: Multiple greedy searches from multiple start nodes, best-case...\n");

//     // define the start node for each query
//     int total_start_nodes = 1024;
//     std::vector<std::vector<uint>> start_nodes(testset_size, std::vector<uint>(total_start_nodes));

//     // creating sa-trees in parallel and 
//     printf(" * defining start nodes: SA-Trees...\n");
//     for (int p = 0; p < total_start_nodes; p++) {

//         // build the distinct sa-tree
//         SATree::SATree* SAT = new SATree::SATree(data_pointer, dimension, dataset_size, space);
//         SAT->random_seed_ = p*3;
//         SAT->verbose_ = false;
//         SAT->build_sample(scaling);

//         // get start nodes for each query in the sa-tree
//         #pragma omp parallel for
//         for (uint q = 0; q < testset_size; q++) {
//             float* query_ptr = test_pointer + q * dimension;
//             start_nodes[q][p] = SAT->search_bruteforce(query_ptr);
//         }

//         delete SAT;
//     }

//     // define the vector of beam sizes
//     std::vector<int> num_starts_vec = {1, 2, 4, 6};
//     for (int ttt = 8; ttt <= 64; ttt += 4) 
//         num_starts_vec.push_back(ttt);
//     // for (int ttt = 64; ttt < 128; ttt += 8) 
//     //     beam_size_vec.push_back(ttt);
//     // for (int ttt = 128; ttt < 256; ttt += 16) 
//     //     beam_size_vec.push_back(ttt);
//     // for (int ttt = 128; ttt < 512; ttt += 32) 
//     //     beam_size_vec.push_back(ttt);
//     // for (int ttt = 512; ttt <= 1024; ttt += 64) 
//     //     beam_size_vec.push_back(ttt);

//     // testing queries as members of the dataset
//     printf("|> Perform Beam Search \n");
//     printf("dataset, D, N, T, k, start_dist (^2), p, num_hops, num_dist, time_search, recall@k\n");
//     for (int num_starts : num_starts_vec) {
//         alg->search_beam_size_ = 1;
//         double average_search_time = 0;
//         bool perfect_recall = false;

//         // perform several runs, get average result
//         for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
//             alg->metric_starting_distance_ = 0;
//             alg->metric_numHops_ = 0;
//             alg->metric_distanceCount_ = 0;

//             std::vector<std::vector<uint>> knn_est(testset_size, std::vector<uint>(k));
//             tStart = std::chrono::high_resolution_clock::now();
//             {
//                 // loop through each query
//                 for (uint q = 0; q < testset_size; q++) {
//                     float* query_ptr = test_pointer + q * dimension;
//                     knn_est[q] = alg->multiple_greedy_searches(query_ptr, k, start_nodes, num_starts);
//                 }
//             }
//             tEnd = std::chrono::high_resolution_clock::now();
//             double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

//             // stats
//             double ave_start = (double) alg->metric_starting_distance_ / (double) (testset_size*num_starts);
//             double ave_hops = (double) alg->metric_numHops_ / (double) testset_size;
//             double ave_distances = (double) alg->metric_distanceCount_ / (double) testset_size;
//             time_search /= (double)testset_size;

//             // measure recall
//             double ave_recall = 0.0f;
//             for (uint q = 0; q < testset_size; q++) {
//                 for (size_t itk = 0; itk < k; itk++) {
//                     uint gt_val = knn_gt[q][itk];
//                     if (std::find(knn_est[q].begin(), knn_est[q].end(), gt_val) != knn_est[q].end()) {
//                         ave_recall += (1.0f);
//                     }
//                 }
//             }
//             ave_recall /= (double)(testset_size * k);
//             if (ave_recall > 0.9999) perfect_recall = true;

//             // avereage time over some trials after warmup trials
//             if (i < test_warmup_trials) continue;
//             average_search_time += time_search;
//             if (i < test_warmup_trials + test_ave_trials - 1) continue;
//             average_search_time /= test_ave_trials;

//             // printf("dataset, D, N, T, k, start_dist (^2), b, num_hops, num_dist, time_search, recall@k\n");
//             printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
//             printf("%.4f, %d, ", ave_start, num_starts);
//             printf("%.2f, %.2f, ", ave_hops, ave_distances);
//             printf("%.4f, %.4f\n", average_search_time * 1000, ave_recall);
//         }

//         if (perfect_recall) break;
//     }
//     return;
// }