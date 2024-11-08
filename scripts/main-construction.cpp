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
#include "../src/graph-hierarchy.hpp"

// dataset parameters
std::string dataset = "";
std::string metric;
uint dimension = 16;
uint dataset_size = 0;
uint testset_size = 1000;
float* data_pointer;
float* test_pointer;
std::vector<std::vector<uint>> knn_gt; 
size_t k = 0;

// initializaitons
std::chrono::high_resolution_clock::time_point tStart, tEnd;
std::chrono::high_resolution_clock::time_point tStart1, tEnd1;

// main script
int main(int argc, char** argv) {
    for (int i = 0; i < argc; i++) printf("%s ", argv[i]);
    printf("\n");
    CLI::App app{"Construct Approximate HSP"};

    // path to dataset
    app.add_option("-d,--dataset", dataset, "dataset");

    // graph parameters
    bool flag_knn = false;
    app.add_option("--knn", flag_knn, "flag_knn");
    int s = 10;
    app.add_option("-s,--s", s, "s");
    int p = 100;
    app.add_option("-p,--p", p, "p");
    int max_neighbors = 32;
    app.add_option("-M,--max_neighbors", max_neighbors, "max_neighbors");
    CLI11_PARSE(app, argc, argv);

    // get the dataset, 
    std::string dataset_path = "";
    distances::SpaceInterface<float>* space;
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

    // intialize the index
    GraphHierarchy* GH = new GraphHierarchy(dataset_size, space, max_neighbors); // just for distances
    for (uint index = 0; index < dataset_size; index++) {
        GH->addPoint(data_pointer + index*dimension, index);
    }
    delete[] data_pointer;

    // Build the kNN Graph
    if (flag_knn) {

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

    } 
    // Build the HSP Graph
    else {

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