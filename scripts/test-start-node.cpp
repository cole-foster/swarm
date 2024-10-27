/**
 * @file main-construction.cpp
 * @author Cole Foster 
 * @brief 
 * @version 0.1
 * @date 2024-08-15
 * 
 * Compiling:
 *      $ g++ main-construction.cpp -o construct -O3 -fopenmp
 *
 * Running:
 *      $ ./construct
 * 
 */
#include "../utils/CLI11.hpp"
#include "../utils/datasets.hpp"
#include "GraphHierarchy/graph-hierarchy.hpp"
#include "sa-tree.hpp"

// dataset parameters
std::string dataset = "";
std::string metric;
uint dimension = 16;
uint dataset_size = 0;
uint testset_size = 1000;
float* data_pointer;
float* test_pointer;
std::vector<std::vector<uint>> gt_knn; 

distances::SpaceInterface<float>* space;

// test params!
int k = 1;
int test_warmup_trials = 3;
int test_ave_trials = 3;

// initializaitons
std::chrono::high_resolution_clock::time_point tStart, tEnd;

void read_fbin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size);
void read_u8bin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size);
std::vector<std::vector<uint>> read_groundtruth(const std::string& filename);

void script_random(GraphHierarchy*);
void script_sat(GraphHierarchy*, int);

// main script
int main(int argc, char** argv) {
    for (int i = 0; i < argc; i++)
        printf("%s ", argv[i]);
    printf("\n");
    CLI::App app{"Construct Approximate HSP"};

    // path to dataset
    app.add_option("-d,--dataset", dataset, "dataset");
    std::string graph_path;
    app.add_option("-G,--graph_path", graph_path, "graph_path");
    int max_neighbors = 32;
    app.add_option("-M,--max_neighbors", max_neighbors, "max_neighbors");

    // sat
    int scaling = 0;
    app.add_option("-s,--scaling", scaling, "scaling");

    app.add_option("-k,--k", k, "k");
    CLI11_PARSE(app, argc, argv);

    if (dataset == "sift") {
        std::string dataset_path = "/users/cfoste18/scratch/datasets/bigann/base.1B.u8bin.crop_nb_10000000";
        read_u8bin(dataset_path, data_pointer, dimension, dataset_size);

        std::string query_path = "/users/cfoste18/scratch/datasets/bigann/query.public.10K.u8bin";
        read_u8bin(query_path, test_pointer, dimension, testset_size);

        std::string gt_path = "/users/cfoste18/scratch/datasets/bigann/bigann-10M";
        gt_knn = read_groundtruth(gt_path);

        space = new distances::L2Space(dimension);
        
    } else if (dataset == "deep") {
        std::string dataset_path = "/users/cfoste18/scratch/datasets/deep1b/base.1B.fbin.crop_nb_10000000";
        read_fbin(dataset_path, data_pointer, dimension, dataset_size);

        std::string query_path = "/users/cfoste18/scratch/datasets/deep1b/query.public.10K.fbin";
        read_fbin(query_path, test_pointer, dimension, testset_size);

        std::string gt_path = "/users/cfoste18/scratch/datasets/deep1b/deep-10M";
        gt_knn = read_groundtruth(gt_path);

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

    // script_random(GH);
    script_sat(GH, scaling);

    // all done!
    delete space;
    delete GH;
    delete test_pointer;
    printf("Done! Have a good day! :)\n");
    return 0;
}


// random starts in parallel
void script_random(GraphHierarchy* GH) {
    printf("Beam search from a random start node\n");

    // define random start nodes in the graph
    std::vector<uint> start_nodes{};
    std::mt19937 gen(7);
    std::uniform_int_distribution<uint> distrib_gen(0, dataset_size-1);
    for (uint q = 0; q < testset_size; q++) {
        start_nodes.push_back(distrib_gen(gen));
    }

    // testing queries as members of the dataset
    printf("|> Perform Search [not in dataset]\n");
    printf("dataset, D, N, T, k, b, start_dist, num_hops, num_dist, time_search, recall@k\n");

    // define num search parameters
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
        GH->search_beam_size_ = beam_size;
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            GH->metric_starting_distance_ = 0;
            GH->metric_numHops_ = 0;
            GH->metric_distanceCount_ = 0;

            std::vector<std::vector<uint>> knn_est(testset_size);
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;
                    knn_est[q] = GH->search_start(query_ptr, start_nodes[q], k);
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
                for (auto gt_val : gt_knn[q]) {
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
            printf("%d, ", beam_size);
            printf("%.4f, %.2f, %.2f, ", ave_start_dist, ave_hops, ave_distances);
            printf("%.4f, %.3f\n", average_search_time * 1000, ave_recall);
        }

        if (perfect_recall) break;
    }
    return;
}


// random starts in parallel
void script_sat(GraphHierarchy* GH, int scaling = 0) {
    printf("Beam search from sat start node\n");

    //> Create the SAT
    printf("|> Building SA-Tree with scaling factor s=%d\n", scaling);
    SATree::SATree* SAT = new SATree::SATree(data_pointer, dimension, dataset_size, space);
    SAT->random_seed_ = 0;
    SAT->verbose_ = false;
    SAT->build(scaling);

    // testing queries as members of the dataset
    printf("|> Perform Search [not in dataset]\n");
    printf("dataset, D, N, T, k, b, start_dist SAT, start_dist GH, num_hops SAT, num_hops GH, num_dist SAT, num_dist GH, time_search, recall@k\n");

    // define num search parameters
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
        GH->search_beam_size_ = beam_size;
        double average_search_time = 0;
        bool perfect_recall = false;

        // perform several runs, get average result
        for (int i = 0; i < test_warmup_trials + test_ave_trials; i++) { // 3 warp up, 3 average
            GH->metric_starting_distance_ = 0;
            GH->metric_numHops_ = 0;
            GH->metric_distanceCount_ = 0;
            SAT->metrics_start_dist_ = 0;
            SAT->metrics_hops_ = 0;
            SAT->metrics_distances_ = 0;

            std::vector<std::vector<uint>> knn_est(testset_size);
            tStart = std::chrono::high_resolution_clock::now();
            {
                // loop through each query
                for (uint q = 0; q < testset_size; q++) {
                    float* query_ptr = test_pointer + q * dimension;
                    uint start_node = SAT->search(query_ptr);
                    knn_est[q] = GH->search_start(query_ptr, start_node, k);
                }
            }
            tEnd = std::chrono::high_resolution_clock::now();
            double time_search = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

            // stats
            time_search /= (double)testset_size;
            double ave_start_sat = (double) SAT->metrics_start_dist_ / (double) testset_size;
            double ave_start_gh = (double) GH->metric_starting_distance_ / (double) testset_size;
            double ave_hops_sat = (double) SAT->metrics_hops_ / (double) testset_size;
            double ave_hops_gh = (double) GH->metric_numHops_ / (double) testset_size;
            double ave_distances_sat = (double) SAT->metrics_distances_ / (double) testset_size;
            double ave_distances_gh = (double) GH->metric_distanceCount_ / (double) testset_size;

            // measure recall
            double ave_recall = 0.0f;
            for (uint q = 0; q < testset_size; q++) {
                for (auto gt_val : gt_knn[q]) {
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

            // printf("dataset, D, N, T, k, b, start_dist SAT, start_dist GH, num_hops SAT, num_hops GH, num_dist SAT, num_dist GH, time_search, recall@k\n");
            printf("%s, %u, %u, %u, %d, ", dataset.c_str(), dimension, dataset_size, testset_size, k);
            printf("%d, ", beam_size);
            printf("%.3f, %.3f, ", ave_start_sat, ave_start_gh);
            printf("%.2f, %.2f, ", ave_hops_sat, ave_hops_gh);
            printf("%.2f, %.2f, ", ave_distances_sat, ave_distances_gh);
            printf("%.4f, %.3f\n", average_search_time * 1000, ave_recall);
        }
        if (perfect_recall) break;
    }

    delete SAT;
    return;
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
