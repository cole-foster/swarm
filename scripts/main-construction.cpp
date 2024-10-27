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

// dataset parameters
std::string dataset = "";
std::string metric;
uint dimension = 16;
uint dataset_size = 0;
uint testset_size = 1000;
float* data_pointer;
float* test_pointer;

// initializaitons
std::chrono::high_resolution_clock::time_point tStart, tEnd;
std::chrono::high_resolution_clock::time_point tStart1, tEnd1;

void read_fbin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size);
void read_u8bin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size);

// main script
int main(int argc, char** argv) {
    for (int i = 0; i < argc; i++)
        printf("%s ", argv[i]);
    printf("\n");
    CLI::App app{"Construct Approximate HSP"};

    // path to dataset
    app.add_option("-d,--dataset", dataset, "dataset");

    // index + graph parameters
    int s = 10;
    app.add_option("-s,--s", s, "s");
    int p = 100;
    app.add_option("-p,--p", p, "p");
    int max_neighbors = 32;
    app.add_option("-M,--max_neighbors", max_neighbors, "max_neighbors");
    CLI11_PARSE(app, argc, argv);

    std::string dataset_path = "";
    distances::SpaceInterface<float>* space;
    if (dataset == "sift") {
        dataset_path = "/users/cfoste18/scratch/datasets/bigann/base.1B.u8bin.crop_nb_10000000";
        read_u8bin(dataset_path, data_pointer, dimension, dataset_size);
        space = new distances::L2Space(dimension);
    } else if (dataset == "deep") {
        dataset_path = "/users/cfoste18/scratch/datasets/deep1b/base.1B.fbin.crop_nb_10000000";
        read_fbin(dataset_path, data_pointer, dimension, dataset_size);
        space = new distances::L2Space(dimension);
    }

    // intialize the index
    GraphHierarchy* GH = new GraphHierarchy(dataset_size, space, max_neighbors); // just for distances
    for (uint index = 0; index < dataset_size; index++) {
        GH->addPoint(data_pointer + index*dimension, index);
    }
    delete[] data_pointer;

    if (true) {

        // fetch or create the graph
        std::string graph_path = "/users/cfoste18/scratch/graphs/aknn/aknn-" + dataset + "-D-" + std::to_string(dimension)
                                    + "-N-" + std::to_string(dataset_size) 
                                    + "-s-" + std::to_string(s) 
                                    + "-p-" + std::to_string(p) 
                                    + "-m-" + std::to_string(max_neighbors) 
                                    + ".bin";
        if (Datasets::file_exists(graph_path)) {
            printf("File already exists: %s\n", graph_path.c_str());
            GH->loadGraph(graph_path, dimension);
        } else {

            // construct the index
            printf("Constructing Graph through Top-Down Construction\n");
            printf(" * scaling = %d\n", s);
            printf(" * p = %d\n", p);
            printf(" * k = %d\n", max_neighbors);
            GH->build_knn_graph(max_neighbors, s, p);
            GH->saveGraph(graph_path, dimension);
        }

    } else {

        // fetch or create the graph
        std::string graph_path = "/users/cfoste18/scratch/graphs/ahsp/ahsp-" + dataset + "-D-" + std::to_string(dimension)
                                    + "-N-" + std::to_string(dataset_size) 
                                    + "-s-" + std::to_string(s) 
                                    + "-p-" + std::to_string(p) 
                                    + "-m-" + std::to_string(max_neighbors) 
                                    + ".bin";
        if (Datasets::file_exists(graph_path)) {
            printf("File already exists: %s\n", graph_path.c_str());
            GH->loadGraph(graph_path, dimension);
        } else {

            // construct the index
            printf("Constructing Graph through Top-Down Construction\n");
            printf(" * scaling = %d\n", s);
            printf(" * p = %d\n", p);
            printf(" * max_neighbors = %d\n", max_neighbors);
            GH->edges_hsp_maxK_ = 1000;
            GH->buildGraph(s, p);
            GH->saveGraph(graph_path, dimension);
        }
    }

    // all done!
    delete space;
    delete GH;
    printf("Done! Have a good day! :)\n");
    return 0;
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
