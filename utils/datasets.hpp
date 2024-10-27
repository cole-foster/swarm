#pragma once

/**
 * @file datasets.hpp
 * @date 2024-02-17
 * 
 * To Do:
 *  - change data_pointer and test_pointer to unique_ptr. Can forego delete[] operations in .cpp files
 * 
 */
#include <sys/stat.h>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>
typedef unsigned uint;

namespace Datasets {

// *** change for different setup
std::string data_directory = "/users/cfoste18/scratch/datasets/";

// datasets
void load_uniform_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                        uint& testset_size);
void load_cluster_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                        uint& testset_size);
void load_glove_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                        uint& testset_size);
void load_deep_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                    uint& testset_size);
void load_sift_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                    uint& testset_size);
void load_laion_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                    uint& testset_size);

// get desired dataset
void fetch_dataset(std::string dataset, float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                   uint& testset_size, std::string& metric) {
    uint desired_dataset_size = dataset_size;
    uint desired_testset_size = testset_size;

    // Get the Dataset
    if (dataset == "uniform") {
        load_uniform_dataset(data_pointer, test_pointer, dimension, dataset_size, testset_size);
        metric = "euclidean";
    } else if (dataset == "cluster") {
        load_cluster_dataset(data_pointer, test_pointer, dimension, dataset_size, testset_size);
        metric = "euclidean";
    } else if (dataset == "glove") {
        load_glove_dataset(data_pointer, test_pointer, dimension, dataset_size, testset_size);
        metric = "cosine";
    } else if (dataset == "deep") {
        load_deep_dataset(data_pointer, test_pointer, dimension, dataset_size, testset_size);
        metric = "euclidean";
    } else if (dataset == "sift") {
        load_sift_dataset(data_pointer, test_pointer, dimension, dataset_size, testset_size);
        metric = "euclidean";
    } else if (dataset == "laion") {
        load_laion_dataset(data_pointer, test_pointer, dimension, dataset_size, testset_size);
        metric = "cosine";
    } else {
        printf("Dataset %s not recognized...\n", dataset.c_str());
    }

    // Define the subset size
    if (desired_dataset_size > 0 && desired_dataset_size < dataset_size) {
        dataset_size = desired_dataset_size;
        // printf("Considering dataset subset with N'=%u\n", dataset_size);
    }
    if (desired_testset_size > 0 && desired_testset_size < testset_size) {
        testset_size = desired_testset_size;
        // printf("Considering testset subset with T'=%u\n", testset_size);
    }
}

// returns true if file exists
inline bool file_exists(std::string filename) {
    struct stat buffer;
    return (stat(filename.c_str(), &buffer) == 0);
}

void normalize_dataset(float*& data_pointer, uint const dimension, uint const dataset_size) {
    size_t dim = (size_t) dimension;
    for (size_t index = 0; index < dataset_size; index++) {

        // find the norm
        double norm = 0;
        for (size_t d = 0; d < dim; d++) {
            norm += (double) (data_pointer[index*dim + d])*(data_pointer[index*dim + d]);
        }
        norm = sqrt(norm);

        // normalize each point
        for (size_t d = 0; d < dim; d++) {
            data_pointer[index*dim + d] = (float) ((double)data_pointer[index*dim + d] / norm);
        }
    }
    return;
}

/**
 * @brief load the Uniform dataset
 *
 * @param data
 * @param dataset_size
 * @param dimension
 */
void load_uniform_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                          uint& testset_size) {
    if (dataset_size <= 1000000) {
        dataset_size = 1000000;  // preset for 1 million
    } else if (dataset_size <= 10000000) {
        dataset_size = 10000000;  // preset for 10 million
    } else {
        dataset_size = 100000000;  // preset for 100 million
    }
    testset_size = 10000;    // preset for 10k
    // printf("Requesting Uniform Dataset, D=%u, N=%u, T=%u\n", dimension, dataset_size, testset_size);

    std::string data_path = data_directory + "uniform/uniform-D-" + std::to_string(dimension) + "-N-" +
                            std::to_string(dataset_size) + ".bin";
    if (file_exists(data_path)) {  // load it

        // printf("  * Loading Dataset from: %s\n", data_path.c_str());
        std::ifstream inputFileStream(data_path, std::ios::binary);
        if (!inputFileStream.is_open()) {
            printf("Open File Error\n");
            exit(0);
        }

        // first, read the dimension and dataset size
        uint read_dimension;
        uint read_size;
        inputFileStream.read((char*)&read_dimension, sizeof(uint));
        inputFileStream.read((char*)&read_size, sizeof(uint));

        // ensure size matches expectation
        if (read_dimension != dimension) {
            printf("  * Dimension read (%u) different than expected (%u)\n", read_dimension, dimension);
            exit(0);
        }
        if (read_size != dataset_size + testset_size) {
            printf("  * Size read (%u) different than expected (%u)\n", read_size, dataset_size + testset_size);
            exit(0);
        }

        // ensure proper file Size
        std::ios::pos_type stream_beginning = inputFileStream.tellg();
        inputFileStream.seekg(0, std::ios::end);
        std::ios::pos_type stream_ending = inputFileStream.tellg();
        size_t total_byte_size = (size_t)(stream_ending - stream_beginning);
        if (read_size != total_byte_size / ((size_t)read_dimension * sizeof(float))) {
            printf("  * Inconsistent File Size\n");
            printf("  * Given N=%u, File=%lu\n", dataset_size, total_byte_size / ((size_t)dimension * sizeof(float)));
            exit(0);
        }

        // initialize float arrays
        data_pointer = new float[dataset_size * dimension];
        test_pointer = new float[testset_size * dimension];

        // transfer dataset to arrays
        inputFileStream.seekg(2 * sizeof(uint), std::ios::beg);
        inputFileStream.read((char*)data_pointer, dimension * dataset_size * sizeof(float));  // dataset
        inputFileStream.read((char*)test_pointer, dimension * testset_size * sizeof(float));  // testset
        inputFileStream.close();

    } else {  // create it and save it

        // create the uniform dataset
        srand(3);
        data_pointer = new float[dataset_size * dimension];
        test_pointer = new float[testset_size * dimension];
        for (uint d = 0; d < dimension; d++) {
            for (uint i = 0; i < dataset_size; i++) {
                data_pointer[i * dimension + d] = (static_cast<float>(rand()) / static_cast<float>(RAND_MAX)) * 2 - 1;
            }
            for (uint i = 0; i < testset_size; i++) {
                test_pointer[i * dimension + d] = (static_cast<float>(rand()) / static_cast<float>(RAND_MAX)) * 2 - 1;
            }
        }

        // save the dataset
        printf("  * Saving Dataset to: %s\n", data_path.c_str());
        std::ofstream outputFileStream(data_path, std::ios::binary);
        if (!outputFileStream.is_open()) {
            printf("  * Open File Error\n");
            exit(0);
        }

        // output the dimension and dataset size
        outputFileStream.write((char*)&dimension, sizeof(uint));
        uint total_size = dataset_size + testset_size;
        outputFileStream.write((char*)&total_size, sizeof(uint));

        // save the dataset
        outputFileStream.write((char*)data_pointer, (size_t)dataset_size * (size_t)dimension * sizeof(float));
        outputFileStream.write((char*)test_pointer, (size_t)testset_size * (size_t)dimension * sizeof(float));

        // done!
        outputFileStream.close();
    }

    // printf("  * done getting Uniform dataset!\n");
    return;
}

/**
 * @brief load the Uniform dataset
 *
 * @param data
 * @param dataset_size
 * @param dimension
 */
void load_cluster_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                          uint& testset_size) {
    dataset_size = 1000000;  // preset for 1 million
    testset_size = 10000;    // preset for 10k
    printf("Requesting Clustered Dataset, D=%u, N=%u, T=%u\n", dimension, dataset_size, testset_size);
    int num_clusters = 100;
    float variance = 0.05;

    std::string data_path = data_directory + "cluster/cluster-100-v-05-D-" + std::to_string(dimension) + "-N-" +
                            std::to_string(dataset_size) + ".bin";
    if (file_exists(data_path)) {  // load it

        printf("  * Loading Dataset from: %s\n", data_path.c_str());
        std::ifstream inputFileStream(data_path, std::ios::binary);
        if (!inputFileStream.is_open()) {
            printf("Open File Error\n");
            exit(0);
        }

        // first, read the dimension and dataset size
        uint read_dimension;
        uint read_size;
        inputFileStream.read((char*)&read_dimension, sizeof(uint));
        inputFileStream.read((char*)&read_size, sizeof(uint));

        // ensure size matches expectation
        if (read_dimension != dimension) {
            printf("  * Dimension read (%u) different than expected (%u)\n", read_dimension, dimension);
            exit(0);
        }
        if (read_size != dataset_size + testset_size) {
            printf("  * Size read (%u) different than expected (%u)\n", read_size, dataset_size + testset_size);
            exit(0);
        }

        // ensure proper file Size
        std::ios::pos_type stream_beginning = inputFileStream.tellg();
        inputFileStream.seekg(0, std::ios::end);
        std::ios::pos_type stream_ending = inputFileStream.tellg();
        size_t total_byte_size = (size_t)(stream_ending - stream_beginning);
        if (read_size != total_byte_size / ((size_t)read_dimension * sizeof(float))) {
            printf("  * Inconsistent File Size\n");
            printf("  * Given N=%u, File=%lu\n", dataset_size, total_byte_size / ((size_t)dimension * sizeof(float)));
            exit(0);
        }

        // initialize float arrays
        data_pointer = new float[dataset_size * dimension];
        test_pointer = new float[testset_size * dimension];

        // transfer dataset to arrays
        inputFileStream.seekg(2 * sizeof(uint), std::ios::beg);
        inputFileStream.read((char*)data_pointer, dimension * dataset_size * sizeof(float));  // dataset
        inputFileStream.read((char*)test_pointer, dimension * testset_size * sizeof(float));  // testset
        inputFileStream.close();

    } else {  // create it and save it

        // create clustered dataset as one array first
        size_t full_size = (size_t) dataset_size + testset_size;
        size_t cluster_size = (size_t) ceil((double)(full_size) / (double)num_clusters);
        full_size = (cluster_size * (unsigned int) num_clusters);
        float* full_pointer = new float[full_size * dimension];

        // preshuffle the indices to avoid grouped indices
        srand(3);
        std::mt19937 rng(11);
        std::vector<unsigned int> indices(full_size, 0);
        std::iota(indices.begin(), indices.end(), 0);       // 0 , 1, 2, ... datasetSize-1
        std::shuffle(indices.begin(), indices.end(), rng);  // shuffle indices by rng seed

        // prepping for gaussian perturbations
        std::default_random_engine generator;

        // add each cluster
        size_t UL_DIMENSION = (size_t)dimension;
        size_t UL_CLUSTERSIZE = (size_t)cluster_size;
        std::vector<float> center_point;
        center_point.resize(dimension);
        size_t c, d, i;
        for (c = 0; c < (size_t) num_clusters; c++) {

            // get the random cluster center
            center_point.resize(dimension);
            if (num_clusters == 1) {  // centered about origin
                for (d = 0; d < UL_DIMENSION; d++) {
                    center_point[d] = 0;
                }
            } else {
                for (d = 0; d < UL_DIMENSION; d++) {
                    center_point[d] = (static_cast<float>(rand()) / static_cast<float>(RAND_MAX)) * 2 - 1;
                }
            }

            // iterate through each dimension, perturbing each by a separate gaussian
            for (d = 0; d < UL_DIMENSION; d++) {
                // initialize the new gaussian
                std::normal_distribution<double> distribution(0.0, variance);

                // generate new gaussian sample along this dimension
                size_t oldIndex, newIndex;
                for (i = 0; i < UL_CLUSTERSIZE; i++) {
                    // account for the shuffling -> new index for the point
                    oldIndex = (c * UL_CLUSTERSIZE) + i;
                    newIndex = (size_t)indices[oldIndex];

                    // sample the gaussian to add some perturbation
                    float perturbation = distribution(generator);
                    full_pointer[newIndex * UL_DIMENSION + d] = center_point[d] + perturbation;
                }
            }
        }

        // save the dataset
        printf("  * Saving Dataset to: %s\n", data_path.c_str());
        std::ofstream outputFileStream(data_path, std::ios::binary);
        if (!outputFileStream.is_open()) {
            printf("  * Open File Error\n");
            exit(0);
        }

        // output the dimension and dataset size
        outputFileStream.write((char*)&dimension, sizeof(uint));
        uint total_size = dataset_size + testset_size;
        outputFileStream.write((char*)&total_size, sizeof(uint));

        // save the dataset
        outputFileStream.write((char*)full_pointer, (size_t)total_size * (size_t)dimension * sizeof(float));

        // done!
        outputFileStream.close();

        // transfer to dataset arrays
        data_pointer = new float[dataset_size * dimension];
        test_pointer = new float[testset_size * dimension];
        memcpy((char*) data_pointer, (char*)full_pointer, (size_t)dataset_size * (size_t)dimension * sizeof(float));
        memcpy((char*) test_pointer, (char*) (full_pointer + dataset_size*dimension), (size_t)testset_size * (size_t)dimension * sizeof(float));

        // delete
        delete[] full_pointer;
    }

    printf("  * done getting Uniform dataset!\n");
    return;
}

/**
 * @brief load the GloVe dataset
 *
 * @param data
 * @param dataset_size
 * @param dimension
 */
void load_glove_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                        uint& testset_size) {
    std::string data_path;
    std::string data_path_binary;  // storing as binary for easy io/shuffle
    if (dimension == 50) {
        data_path = data_directory + "GloVe/glove.twitter.27B.50d.txt";
        data_path_binary = data_directory + "GloVe/glove.twitter.27B.50d.bin";
    } else if (dimension == 100) {
        data_path = data_directory + "GloVe/glove.twitter.27B.100d.txt";
        data_path_binary = data_directory + "GloVe/glove.twitter.27B.100d.bin";
    } else if (dimension == 200) {
        data_path = data_directory + "GloVe/glove.twitter.27B.200d.txt";
        data_path_binary = data_directory + "GloVe/glove.twitter.27B.200d.bin";
    } else if (dimension == 300) {
        data_path = data_directory + "GloVe/glove.twitter.27B.300d.txt";
        data_path_binary = data_directory + "GloVe/glove.twitter.27B.300d.bin";
    } else {
        dimension = 100;
        data_path = data_directory + "GloVe/glove.twitter.27B.100d.txt";
        data_path_binary = data_directory + "GloVe/glove.twitter.27B.100d.bin";
    }
    dataset_size = 1193514;
    testset_size = 10000;
    dataset_size -= testset_size;
    printf("Glove-%d\n", dimension);
    printf("    * dimension: %u, dataset size: %u, testset size: %u\n", dimension, dataset_size, testset_size);

    // if binary exists, great: load it
    if (file_exists(data_path_binary)) {
        printf("  * Loading Dataset from: %s\n", data_path_binary.c_str());
        std::ifstream inputFileStream(data_path_binary, std::ios::binary);
        if (!inputFileStream.is_open()) {
            printf("Open File Error\n");
            exit(0);
        }

        // first, read the dimension and dataset size
        uint read_dimension;
        uint read_size;
        inputFileStream.read((char*)&read_dimension, sizeof(uint));
        inputFileStream.read((char*)&read_size, sizeof(uint));

        // ensure size matches expectation
        if (read_dimension != dimension) {
            printf("  * Dimension read (%u) different than expected (%u)\n", read_dimension, dimension);
            exit(0);
        }
        if (read_size != dataset_size + testset_size) {
            printf("  * Size read (%u) different than expected (%u)\n", read_size, dataset_size + testset_size);
            exit(0);
        }

        // ensure proper file Size
        std::ios::pos_type stream_beginning = inputFileStream.tellg();
        inputFileStream.seekg(0, std::ios::end);
        std::ios::pos_type stream_ending = inputFileStream.tellg();
        size_t total_byte_size = (size_t)(stream_ending - stream_beginning);
        if (read_size != total_byte_size / ((size_t)read_dimension * sizeof(float))) {
            printf("  * Inconsistent File Size\n");
            printf("  * Given N=%u, File=%lu\n", dataset_size, total_byte_size / ((size_t)dimension * sizeof(float)));
            exit(0);
        }

        // initialize float arrays
        data_pointer = new float[dataset_size * dimension];
        test_pointer = new float[testset_size * dimension];

        // transfer dataset to arrays
        inputFileStream.seekg(2 * sizeof(uint), std::ios::beg);
        inputFileStream.read((char*)data_pointer, dimension * dataset_size * sizeof(float));  // dataset
        inputFileStream.read((char*)test_pointer, dimension * testset_size * sizeof(float));  // testset
        inputFileStream.close();

        // otherwise, load from txt files and save as binary
    } else {
        float* temp_data_storage;

        // open file and load embeddings
        std::ifstream file(data_path.c_str());
        if (file.is_open()) {
            temp_data_storage = new float[(dataset_size + testset_size) * dimension];
            std::string line, word;

            // grab each line
            uint index = 0;
            while (std::getline(file, line)) {
                if (line == "") break;
                std::stringstream lineSS(line);

                // discard first word as the actual word
                std::getline(lineSS, word, ' ');

                // get the vector embedding
                for (uint d = 0; d < dimension; d++) {
                    std::getline(lineSS, word, ' ');
                    temp_data_storage[index * dimension + d] = std::atof(word.c_str());
                }
                index++;
            }
        } else {
            printf("Open File Error\n");
            exit(0);
        }
        file.close();

        // shuffling dataset
        printf("Shuffling dataset\n");
        std::mt19937 rng(7);
        std::vector<uint> indices(dataset_size + testset_size, 0);
        std::iota(indices.begin(), indices.end(), 0);       // 0 , 1, 2, ... datasetSize-1
        std::shuffle(indices.begin(), indices.end(), rng);  // shuffle indices by rng seed

        // initialize data pointers
        data_pointer = new float[dataset_size * dimension];
        test_pointer = new float[testset_size * dimension];

        // for all points in newly shuffled order
        uint oldIndex = 0, newIndex = 0;
        for (newIndex = 0; newIndex < dataset_size; newIndex++) {
            oldIndex = indices[newIndex];
            for (uint d = 0; d < dimension; d++) {
                data_pointer[(newIndex * dimension) + d] = temp_data_storage[(oldIndex * dimension) + d];
            }
        }
        for (uint q = 0; q < testset_size; q++) {
            newIndex = dataset_size + q;
            oldIndex = indices[newIndex];
            for (uint d = 0; d < dimension; d++) {
                test_pointer[(q * dimension) + d] = temp_data_storage[(oldIndex * dimension) + d];
            }
        }

        delete[] temp_data_storage;

        // save the data_pointer and test_pointer
        printf("  * Saving Dataset to: %s\n", data_path_binary.c_str());
        std::ofstream outputFileStream(data_path_binary, std::ios::binary);
        if (!outputFileStream.is_open()) {
            printf("  * Open File Error\n");
            exit(0);
        }

        // output the dimension and dataset size
        outputFileStream.write((char*)&dimension, sizeof(uint));
        uint total_size = dataset_size + testset_size;
        outputFileStream.write((char*)&total_size, sizeof(uint));

        // save the dataset
        outputFileStream.write((char*)data_pointer, (size_t)dataset_size * (size_t)dimension * sizeof(float));
        outputFileStream.write((char*)test_pointer, (size_t)testset_size * (size_t)dimension * sizeof(float));

        // done!
        outputFileStream.close();
    }

    // dataset should not be normalized here... depends on the metric used
    // printf("  * Normalizing the dataset...\n");
    // for (uint index = 0; index < dataset_size; index++) {
    //     float norm = 0;
    //     for (uint d = 0; d < dimension; d++) {
    //         norm += data_pointer[index*dimension+d]*data_pointer[index*dimension+d];
    //     }
    //     norm = std::sqrt(norm);
    //     for (uint d = 0; d < dimension; d++) {
    //         data_pointer[index*dimension+d] = data_pointer[index*dimension+d] / norm;
    //     }
    // }
    // for (uint index = 0; index < testset_size; index++) {
    //     float norm = 0;
    //     for (uint d = 0; d < dimension; d++) {
    //         norm += test_pointer[index*dimension+d]*test_pointer[index*dimension+d];
    //     }
    //     norm = std::sqrt(norm);
    //     for (uint d = 0; d < dimension; d++) {
    //         test_pointer[index*dimension+d] = test_pointer[index*dimension+d] / norm;
    //     }
    // }

    printf("Done getting GloVe dataset!\n");
    return;
}

void load_deep_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                       uint& testset_size) {
    // std::string data_path = data_directory + "DEEP/deep1b_gt/deep1b/deep1M_base.fvecs";
    std::string data_path = data_directory + "DEEP/DEEP1M.fvecs";
    std::string test_path = data_directory + "DEEP/deep1b_gt/deep1b/deep1B_queries.fvecs";
    dimension = 96;
    dataset_size = 1000000;
    testset_size = 10000;

    {
        printf("  * Loading Dataset from: %s\n", data_path.c_str());
        std::ifstream inputFileStream(data_path, std::ios::binary);
        if (!inputFileStream.is_open()) {
            printf("Open File Error\n");
            exit(0);
        }

        // ensure proper file Size
        std::ios::pos_type stream_beginning = inputFileStream.tellg();
        inputFileStream.seekg(0, std::ios::end);
        std::ios::pos_type stream_ending = inputFileStream.tellg();
        size_t total_byte_size = (size_t)(stream_ending - stream_beginning);
        if (dataset_size != total_byte_size / ((size_t)(dimension + 1) * sizeof(float))) {
            printf("  * Inconsistent File Size\n");
            printf("  * Given N=%u, File=%lu\n", dataset_size,
                   total_byte_size / ((size_t)(dimension + 1) * sizeof(float)));
            exit(0);
        }
        inputFileStream.seekg(0, std::ios::beg); // back to beginning

        // read each element
        uint read_dimension;
        data_pointer = new float[dataset_size * dimension];
        for (uint i = 0; i < dataset_size; i++) {
            inputFileStream.read((char*)&read_dimension, sizeof(uint));                              // dimension
            // if (i == 10) printf("d=%u\n", read_dimension);
            inputFileStream.read((char*)(data_pointer + i * dimension), dimension * sizeof(float));  // vector
            // if (i == 10) {
            //     for (uint d = 0; d < dimension; d++) {
            //         printf("%.3f,", data_pointer[i*dimension + d]);
            //     }
            //     printf("\n");
            // }
        }

        inputFileStream.close();
    }

    {
        printf("  * Loading Testset from: %s\n", test_path.c_str());
        std::ifstream inputFileStream(test_path, std::ios::binary);
        if (!inputFileStream.is_open()) {
            printf("Open File Error\n");
            exit(0);
        }

        // ensure proper file Size
        inputFileStream.seekg(0, std::ios::beg); // 
        std::ios::pos_type stream_beginning = inputFileStream.tellg();
        inputFileStream.seekg(0, std::ios::end);
        std::ios::pos_type stream_ending = inputFileStream.tellg();
        size_t total_byte_size = (size_t)(stream_ending - stream_beginning);
        if (testset_size != total_byte_size / ((size_t)(dimension + 1) * sizeof(float))) {
            printf("  * Inconsistent File Size\n");
            printf("  * Given T=%u, File=%lu\n", testset_size, total_byte_size / ((size_t)(dimension + 1) * sizeof(float)));
            // exit(0);
        }
        inputFileStream.seekg(0, std::ios::beg); // 

        // read each element
        uint read_dimension;
        test_pointer = new float[testset_size * dimension];
        for (uint i = 0; i < testset_size; i++) { // testset_size
            inputFileStream.read((char*)&read_dimension, sizeof(uint));  // dimension
            inputFileStream.read((char*)(test_pointer + i * dimension), dimension * sizeof(float));  // vector
        }

        inputFileStream.close();
    }
};


// FIX THIS??
void load_sift_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                       uint& testset_size) {
    std::string data_path = data_directory + "sift/sift_base.fvecs";
    std::string test_path = data_directory + "sift/sift_query.fvecs";
    dimension = 128;
    dataset_size = 1000000;
    testset_size = 10000;

    // read dataset
    {
        // printf("  * Loading Dataset from: %s\n", data_path.c_str());
        std::ifstream inputFileStream(data_path);  //, std::ios::binary);
        if (!inputFileStream.is_open()) {
            printf("Open File Error\n");
            exit(0);
        }

        // check dimension
        int read_dimension;
        inputFileStream.read((char*)&read_dimension, sizeof(int));  // dimension
        if (read_dimension != dimension) {
            printf("Issue with read dimension %d: expected %u\n", read_dimension, dimension);
        }

        // ensure proper file Size
        inputFileStream.seekg(0, std::ios::beg);
        std::ios::pos_type stream_beginning = inputFileStream.tellg();
        inputFileStream.seekg(0, std::ios::end);
        std::ios::pos_type stream_ending = inputFileStream.tellg();
        size_t total_byte_size = (size_t)(stream_ending - stream_beginning);
        size_t read_dataset_size = total_byte_size / (4 + dimension * sizeof(float));
        if (read_dataset_size != dataset_size) {
            printf("Issue with read dataset_size %u: expected %u\n", read_dataset_size, dataset_size);
        }

        // read each element
        inputFileStream.seekg(0, std::ios::beg);
        data_pointer = new float[dataset_size * dimension];
        for (uint i = 0; i < dataset_size; i++) {
            inputFileStream.read((char*)&read_dimension, sizeof(int));                               // dimension
            inputFileStream.read((char*)(data_pointer + i * dimension), dimension * sizeof(float));  // vector
        }

        inputFileStream.close();
    }

    // read testset
    {
        // printf("  * Loading Testset from: %s\n", test_path.c_str());
        std::ifstream inputFileStream(test_path);  //, std::ios::binary);
        if (!inputFileStream.is_open()) {
            printf("Open File Error\n");
            exit(0);
        }

        // check dimension
        int read_dimension;
        inputFileStream.read((char*)&read_dimension, sizeof(int));  // dimension
        if (read_dimension != dimension) {
            printf("Issue with read dimension %d: expected %u\n", read_dimension, dimension);
        }

        // ensure proper file Size
        inputFileStream.seekg(0, std::ios::beg);
        std::ios::pos_type stream_beginning = inputFileStream.tellg();
        inputFileStream.seekg(0, std::ios::end);
        std::ios::pos_type stream_ending = inputFileStream.tellg();
        size_t total_byte_size = (size_t)(stream_ending - stream_beginning);
        size_t read_testset_size = total_byte_size / (4 + dimension * sizeof(float));
        if (read_testset_size != testset_size) {
            printf("Issue with read testset_size %u: expected %u\n", read_testset_size, testset_size);
        }

        // read each element
        inputFileStream.seekg(0, std::ios::beg);
        test_pointer = new float[testset_size * dimension];
        for (uint i = 0; i < testset_size; i++) {
            inputFileStream.read((char*)&read_dimension, sizeof(int));                               // dimension
            inputFileStream.read((char*)(test_pointer + i * dimension), dimension * sizeof(float));  // vector
        }

        inputFileStream.close();
    }
};

void load_laion_dataset(float*& data_pointer, float*& test_pointer, uint& dimension, uint& dataset_size,
                        uint& testset_size) {
    std::string data_path;
    std::string query_path; 
    dimension = 768;
    if (dataset_size > 0 && dataset_size <= 300000) {
        data_path = data_directory + "LAION/clip768v2/300K/laion_dataset.bin";
        dataset_size = 300000;
        query_path = data_directory + "LAION/clip768v2/300K/laion_queries.bin";
    } else {
        data_path = data_directory + "LAION/clip768v2/10M/laion_dataset.bin";
        dataset_size = 10120191;
        query_path = data_directory + "LAION/clip768v2/10M/laion_queries.bin";
    }
    testset_size = 10000;
    // printf("dataset: LAION-%d\n", dimension);
    // printf("    * dimension: %u, dataset size: %u, testset size: %u\n", dimension, dataset_size, testset_size);

    // load the dataest
    {
        printf("  * Loading Dataset from: %s\n", data_path.c_str());
        std::ifstream inputFileStream(data_path, std::ios::binary);
        if (!inputFileStream.is_open()) {
            printf("Open File Error\n");
            exit(0);
        }

        // ensure proper file Size
        inputFileStream.seekg(0, std::ios::beg);
        std::ios::pos_type stream_beginning = inputFileStream.tellg();
        inputFileStream.seekg(0, std::ios::end);
        std::ios::pos_type stream_ending = inputFileStream.tellg();
        size_t total_byte_size = (size_t)(stream_ending - stream_beginning);
        if (dataset_size != total_byte_size / ((size_t)dimension * sizeof(float))) {
            printf("  * Inconsistent File Size\n");
            printf("  * Given N=%u, File=%lu\n", dataset_size, total_byte_size / ((size_t)dimension * sizeof(float)));
            exit(0);
        }

        // initialize float arrays
        size_t num_elements = (size_t) dimension * (size_t) dataset_size;
        inputFileStream.seekg(0, std::ios::beg);
        data_pointer = new float[num_elements];
        inputFileStream.read((char*)data_pointer, num_elements * sizeof(float));  // dataset
        inputFileStream.close();
    }

    // read test set
    {
        printf("  * Loading query set from: %s\n", query_path.c_str());
        std::ifstream inputFileStream(query_path, std::ios::binary);
        if (!inputFileStream.is_open()) {
            printf("Open File Error\n");
            exit(0);
        }

        // ensure proper file Size
        inputFileStream.seekg(0, std::ios::beg);
        std::ios::pos_type stream_beginning = inputFileStream.tellg();
        inputFileStream.seekg(0, std::ios::end);
        std::ios::pos_type stream_ending = inputFileStream.tellg();
        size_t total_byte_size = (size_t)(stream_ending - stream_beginning);
        if (testset_size != total_byte_size / ((size_t)dimension * sizeof(float))) {
            printf("  * Inconsistent File Size\n");
            printf("  * Given N=%u, File=%lu\n", dataset_size, total_byte_size / ((size_t)dimension * sizeof(float)));
            exit(0);
        }

        // initialize float arrays
        inputFileStream.seekg(0, std::ios::beg);
        test_pointer = new float[testset_size * dimension];
        inputFileStream.read((char*)test_pointer, testset_size * dimension * sizeof(float));  // testset
        inputFileStream.close();
    }

    printf("Done getting LAION dataset!\n");
    return;
};


};  // namespace Utils