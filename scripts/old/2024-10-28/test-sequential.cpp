/**
 * @file test-sequential.cpp
 * @author Cole Foster 
 * @brief 
 * @version 0.1
 * @date 2024-10-26
 * 
 * Compiling:
 *      $ g++ test-sequential.cpp -o bin_sequential -O3 -fopenmp -march=native
 * 
 */
#include "../utils/CLI11.hpp"
#include "../utils/datasets.hpp"
#include "../src/graph-hierarchy.hpp"
#include "../src/sa-tree.hpp"

// dataset parameters
std::string dataset = "";
distances::SpaceInterface<float>* space;
uint dimension = 16;
uint dataset_size = 0;
uint testset_size = 1000;
float* data_pointer;
float* test_pointer;
std::vector<std::vector<uint>> knn_gt; 

// test params!
int k = 1;
int test_warmup_trials = 0; // 3
int test_ave_trials = 1; // 3

// initializaitons
std::chrono::high_resolution_clock::time_point tStart, tEnd;

void script_random(GraphHierarchy*, int);
void script_sat(GraphHierarchy*, int, int);

// main script
int main(int argc, char** argv) {
    for (int i = 0; i < argc; i++)
        printf("%s ", argv[i]);
    printf("\n");
    CLI::App app{"Construct Approximate HSP"};

    // dataset
    app.add_option("-d,--dataset", dataset, "dataset");

    // graph 
    std::string graph_path;
    app.add_option("-G,--graph_path", graph_path, "graph_path");
    int max_neighbors = 32;
    app.add_option("-M,--max_neighbors", max_neighbors, "max_neighbors");

    // sa tree params
    int scaling = 0;
    app.add_option("-s,--scaling", scaling, "scaling");

    // search params
    app.add_option("-k,--k", k, "k");
    int beam_size = 1;
    app.add_option("-b,--beam_size", beam_size, "beam_size");

    CLI11_PARSE(app, argc, argv);

    if (dataset == "sift") {
        Datasets::SIFT10M(data_pointer, dimension, dataset_size, test_pointer, testset_size, knn_gt);
        space = new distances::L2Space(dimension);
        
    } else if (dataset == "deep") {
        Datasets::DEEP10M(data_pointer, dimension, dataset_size, test_pointer, testset_size, knn_gt);
        space = new distances::L2Space(dimension);
    }

    // intialize the index
    GraphHierarchy* GH = new GraphHierarchy(dataset_size, space, max_neighbors); // just for distances
    for (uint index = 0; index < dataset_size; index++) {
        GH->addPoint(data_pointer + index*dimension, index);
    }
    // delete[] data_pointer;

    // fetch or create the graph
    if (Datasets::file_exists(graph_path)) {
        GH->loadGraph(graph_path, dimension);
    } else {
        printf("Graph not found: %s\n", graph_path.c_str());
    }

    // script_random(GH, beam_size);
    script_sat(GH, scaling, beam_size);

    // all done!
    delete space;
    delete GH;
    delete data_pointer;
    delete test_pointer;
    printf("Done! Have a good day! :)\n");
    return 0;
}


// random starts in parallel
void script_random(GraphHierarchy* GH, int beam_size) {
    printf("Multiple greedy searches with greedy/small-beam\n");

    // define num search parameters
    std::vector<int> num_search_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt < 64; ttt += 4) 
        num_search_vec.push_back(ttt);
    for (int ttt = 64; ttt < 128; ttt += 8) 
        num_search_vec.push_back(ttt);
    for (int ttt = 128; ttt <= 256; ttt += 16) 
        num_search_vec.push_back(ttt);

    // define random start nodes in the graph
    std::vector<uint> start_nodes{};
    std::mt19937 gen(7);
    std::uniform_int_distribution<uint> distrib_gen(0, dataset_size-1);
    for (int p = 0; p < 256; p++) {
        start_nodes.push_back(distrib_gen(gen));
    }

    // testing queries as members of the dataset
    printf("|> Perform Search [not in dataset]\n");
    printf("dataset, D, N, T, k, b, p, num_hops, num_dist, time_search, recall@k\n");

    // search for each beam size
    GH->search_beam_size_ = beam_size;
    for (int num_searches : num_search_vec) {
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            GH->metric_starting_distance_ = 0;
            GH->metric_numHops_ = 0;
            GH->metric_distanceCount_ = 0;

            std::vector<std::vector<uint>> knn_est(testset_size, std::vector<uint>(k));
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;

                    // multiple searches, updating pq from each search
                    UniquePriorityQueue res;
                    for (int p = 0; p < num_searches; p++) {
                        GH->search_start_sequential(query_ptr, start_nodes[p], k, res);
                    }

                    // convert to vec
                    while (res.size() > k) res.pop();
                    for (int j = k - 1; j >= 0; j--) {
                        knn_est[q][j] = res.top().second;
                        res.pop();
                    }
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

            // stats
            time_search /= (double)testset_size;
            double ave_start_dist = (double) GH->metric_starting_distance_ / (double) testset_size;
            double ave_hops = (double) GH->metric_numHops_ / (double) testset_size;
            double ave_distances = (double) GH->metric_distanceCount_ / (double) testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (auto gt_val : knn_gt[q]) {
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

            // printf("dataset, D, N, T, k, b, start_dist, num_hops, num_dist, time_search, recall@k\n");
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%d, %d, ", beam_size, num_searches);
            printf("%.2f, %.2f, ", ave_hops, ave_distances);
            printf("%.4f, %.3f\n", average_search_time * 1000, ave_recall);
        }

        if (perfect_recall) break;
    }
    return;
}

// random starts in parallel
void script_sat(GraphHierarchy* GH, int scaling, int beam_size) {
    printf("Multiple greedy searches with greedy/small-beam\n");

    // define num search parameters
    std::vector<int> num_search_vec = {1, 2, 4, 6};
    for (int ttt = 8; ttt <= 32; ttt += 4) 
        num_search_vec.push_back(ttt);
    // for (int ttt = 8; ttt < 64; ttt += 4) 
    //     num_search_vec.push_back(ttt);
    // for (int ttt = 64; ttt < 128; ttt += 8) 
    //     num_search_vec.push_back(ttt);
    // for (int ttt = 128; ttt <= 256; ttt += 16) 
    //     num_search_vec.push_back(ttt);

    // create the SA-Trees
    printf("|> Building SA-Tree with scaling factor s=%d\n", scaling);
    std::vector<SATree::SATree*> SATS(32);
    #pragma omp parallel for
    for (int p = 0; p < 32; p++) {
        SATS[p] = new SATree::SATree(data_pointer, dimension, dataset_size, space);
        SATS[p]->random_seed_ = p*3;
        SATS[p]->verbose_ = false;
        SATS[p]->build(scaling);
    }

    // testing queries as members of the dataset
    printf("|> Perform Search [not in dataset]\n");
    printf("dataset, D, N, T, k, b, p, num_hops, num_dist, time_search, recall@k\n");

    // search for each beam size
    GH->search_beam_size_ = beam_size;
    for (int num_searches : num_search_vec) {
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            GH->metric_starting_distance_ = 0;
            GH->metric_numHops_ = 0;
            GH->metric_distanceCount_ = 0;

            std::vector<std::vector<uint>> knn_est(testset_size, std::vector<uint>(k));
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;

                    // multiple searches, updating pq from each search
                    UniquePriorityQueue res;
                    for (int p = 0; p < num_searches; p++) {
                        uint start_node = SATS[p]->search(query_ptr);
                        GH->search_start_sequential(query_ptr, start_node, k, res);
                    }

                    // convert to vec
                    while (res.size() > k) res.pop();
                    for (int j = k - 1; j >= 0; j--) {
                        knn_est[q][j] = res.top().second;
                        res.pop();
                    }
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

            // stats
            time_search /= (double)testset_size;
            double ave_start_dist = (double) GH->metric_starting_distance_ / (double) testset_size;
            double ave_hops = (double) GH->metric_numHops_ / (double) testset_size;
            double ave_distances = (double) GH->metric_distanceCount_ / (double) testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (auto gt_val : knn_gt[q]) {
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

            // printf("dataset, D, N, T, k, b, start_dist, num_hops, num_dist, time_search, recall@k\n");
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%d, %d, ", beam_size, num_searches);
            printf("%.2f, %.2f, ", ave_hops, ave_distances);
            printf("%.4f, %.3f\n", average_search_time * 1000, ave_recall);
        }

        if (perfect_recall) break;
    }
    return;
}



// // random starts in parallel
// void script_sat(GraphHierarchy* GH, int scaling = 0) {
//     printf("Beam search from sat start node\n");

//     //> Create the SAT
//     printf("|> Building SA-Tree with scaling factor s=%d\n", scaling);
//     SATree::SATree* SAT = new SATree::SATree(data_pointer, dimension, dataset_size, space);
//     SAT->random_seed_ = 0;
//     SAT->verbose_ = false;
//     SAT->build(scaling);

//     // testing queries as members of the dataset
//     printf("|> Perform Search [not in dataset]\n");
//     printf("dataset, D, N, T, k, b, start_dist SAT, start_dist GH, num_hops SAT, num_hops GH, num_dist SAT, num_dist GH, time_search, recall@k\n");

//     // define num search parameters
//     std::vector<int> beam_size_vec = {1, 2, 4, 6};
//     for (int ttt = 8; ttt < 64; ttt += 4) 
//         beam_size_vec.push_back(ttt);
//     for (int ttt = 64; ttt < 128; ttt += 8) 
//         beam_size_vec.push_back(ttt);
//     for (int ttt = 128; ttt < 256; ttt += 16) 
//         beam_size_vec.push_back(ttt);
//     for (int ttt = 256; ttt < 512; ttt += 32) 
//         beam_size_vec.push_back(ttt);
//     for (int ttt = 512; ttt < 1024; ttt += 64) 
//         beam_size_vec.push_back(ttt);

//     // search for each beam size
//     for (int beam_size : beam_size_vec) {
//         if (beam_size < k) continue;
//         GH->search_beam_size_ = beam_size;
//         double average_search_time = 0;
//         bool perfect_recall = false;

//         // perform several runs, get average result
//         for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
//             GH->metric_starting_distance_ = 0;
//             GH->metric_numHops_ = 0;
//             GH->metric_distanceCount_ = 0;
//             SAT->metrics_start_dist_ = 0;
//             SAT->metrics_hops_ = 0;
//             SAT->metrics_distances_ = 0;

//             std::vector<std::vector<uint>> knn_est(testset_size);
//             tStart = std::chrono::high_resolution_clock::now();
//             {
//                 // loop through each query
//                 for (uint q = 0; q < testset_size; q++) {
//                     float* query_ptr = test_pointer + q * dimension;
//                     uint start_node = SAT->search(query_ptr);
//                     knn_est[q] = GH->search_start(query_ptr, start_node, k);
//                 }
//             }
//             tEnd = std::chrono::high_resolution_clock::now();
//             double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

//             // stats
//             time_search /= (double)testset_size;
//             double ave_start_sat = (double) SAT->metrics_start_dist_ / (double) testset_size;
//             double ave_start_gh = (double) GH->metric_starting_distance_ / (double) testset_size;
//             double ave_hops_sat = (double) SAT->metrics_hops_ / (double) testset_size;
//             double ave_hops_gh = (double) GH->metric_numHops_ / (double) testset_size;
//             double ave_distances_sat = (double) SAT->metrics_distances_ / (double) testset_size;
//             double ave_distances_gh = (double) GH->metric_distanceCount_ / (double) testset_size;

//             // measure recall
//             double ave_recall = 0.0f;
//             for (uint q = 0; q < testset_size; q++) {
//                 for (auto gt_val : knn_gt[q]) {
//                     if (std::find(knn_est[q].begin(), knn_est[q].end(), gt_val) != knn_est[q].end()) {
//                         ave_recall += (1.0f);
//                     }
//                 }
//             }
//             ave_recall /= (double)(testset_size * k);
//             if (ave_recall > 0.999) perfect_recall = true;

//             // avereage time over some trials after warmup trials
//             if (i < test_warmup_trials) continue;
//             average_search_time += time_search;
//             if (i < test_warmup_trials + test_ave_trials - 1) continue;
//             average_search_time /= 3;

//             // printf("dataset, D, N, T, k, b, start_dist SAT, start_dist GH, num_hops SAT, num_hops GH, num_dist SAT, num_dist GH, time_search, recall@k\n");
//             printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
//             printf("%d, ", beam_size);
//             printf("%.3f, %.3f, ", ave_start_sat, ave_start_gh);
//             printf("%.2f, %.2f, ", ave_hops_sat, ave_hops_gh);
//             printf("%.2f, %.2f, ", ave_distances_sat, ave_distances_gh);
//             printf("%.4f, %.3f\n", average_search_time * 1000, ave_recall);
//         }
//         if (perfect_recall) break;
//     }

//     delete SAT;
//     return;
// }
