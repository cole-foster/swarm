#pragma once

/**
 * @file datasets.hpp
 * @date 2024-10-26
 * 
 * Getting datasets downloaded from big-ann
 * for cvpr 2024
 * 
 */
#include <sys/stat.h>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>
#include "../include/HighFive/include/highfive/H5File.hpp"
typedef unsigned uint;

namespace Datasets {

inline bool file_exists(std::string filename);
std::vector<std::vector<uint>> read_groundtruth(const std::string& filename, int k);
void read_fbin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size);
void read_u8bin(const std::string& filename, float*& data_pointer, uint& dimension, uint& dataset_size);


// sift-10m dataset... metric == euclidean
void SIFT10M(float*& data_pointer, uint& dimension, uint& dataset_size, float*& test_pointer, uint& testset_size, std::vector<std::vector<uint>>& gt_knn, int k) {
    std::string dataset_path = "/users/cfoste18/scratch/datasets/bigann/base.1B.u8bin.crop_nb_10000000";
    read_u8bin(dataset_path, data_pointer, dimension, dataset_size);

    std::string query_path = "/users/cfoste18/scratch/datasets/bigann/query.public.10K.u8bin";
    read_u8bin(query_path, test_pointer, dimension, testset_size);

    std::string gt_path = "/users/cfoste18/scratch/datasets/bigann/bigann-10M";
    gt_knn = read_groundtruth(gt_path, k);
    return;
}

// deep-10m dataset... metric == euclidean
void DEEP10M(float*& data_pointer, uint& dimension, uint& dataset_size, float*& test_pointer, uint& testset_size, std::vector<std::vector<uint>>& gt_knn, int k) {
    std::string dataset_path = "/users/cfoste18/scratch/datasets/deep1b/base.1B.fbin.crop_nb_10000000";
    read_fbin(dataset_path, data_pointer, dimension, dataset_size);

    std::string query_path = "/users/cfoste18/scratch/datasets/deep1b/query.public.10K.fbin";
    read_fbin(query_path, test_pointer, dimension, testset_size);

    std::string gt_path = "/users/cfoste18/scratch/datasets/deep1b/deep-10M";
    gt_knn = read_groundtruth(gt_path, k);
    return;
}

// deep-10m dataset... metric == euclidean
void glove(float*& data_pointer, uint& dimension, uint& dataset_size, float*& test_pointer, uint& testset_size, std::vector<std::vector<uint>>& gt_knn, int k) {
    std::string h5_path = "/users/cfoste18/scratch/datasets/glove/glove-100-angular.hdf5";

    try {
        // Open the HDF5 file
        HighFive::File file(h5_path, HighFive::File::ReadOnly);

        // get the dataset
        {
            auto dataset = file.getDataSet("train");
            std::vector<size_t> dims = dataset.getDimensions();
            dataset_size = (uint) dims[0];
            dimension = (uint) dims[1];

            std::vector<std::vector<float>> data_vector(dataset_size, std::vector<float>(dimension));
            dataset.read(data_vector);

            // convert to data pointer
            data_pointer = new float[dims[0] * dims[1]];
            for (size_t i = 0; i < dims[0]; i++) {
                memcpy(data_pointer + i*dimension, data_vector[i].data(), dimension*sizeof(float));
            }
        }

        // get the testset
        {
            auto dataset = file.getDataSet("test");
            std::vector<size_t> dims = dataset.getDimensions();
            testset_size = (uint) dims[0];
            if (dimension != dims[1]) throw std::runtime_error("issue!");
            
            std::vector<std::vector<float>> data_vector(testset_size, std::vector<float>(dimension));
            dataset.read(data_vector);

            // convert to data pointer
            test_pointer = new float[dims[0] * dims[1]];
            for (size_t i = 0; i < dims[0]; i++) {
                memcpy(test_pointer + i*dimension, data_vector[i].data(), dimension*sizeof(float));
            }
        }

        // get the neighbors
        {
            auto dataset = file.getDataSet("neighbors");
            std::vector<size_t> dims = dataset.getDimensions();
            if (testset_size != dims[0]) throw std::runtime_error("issue!");
            size_t read_k = dims[1];

            // std::vector<std::vector<uint>> data_vector(testset_size, std::vector<float>(read_k));
            dataset.read(gt_knn);

            // convert to data pointer
            for (uint i = 0; i < testset_size; i++) {
                gt_knn[i].resize(k);
            }
        }

    } catch (const HighFive::Exception &err) {
        std::cerr << "Error: " << err.what() << std::endl;
        return;
    }

    return;
}





//
//
//
//          HELPER FUNCTIONS
//
//
//




// returns true if file exists
inline bool file_exists(std::string filename) {
    struct stat buffer;
    return (stat(filename.c_str(), &buffer) == 0);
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

std::vector<std::vector<uint>> read_groundtruth(const std::string& filename, int k = 0) {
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
    std::vector<std::vector<uint>> neighbors(read_queries, std::vector<uint>(read_k));
    std::vector<std::vector<float>> distances(read_queries, std::vector<float>(read_k));

    // Read all the vectors
    std::vector<int> temp_vec_int(read_k);
    for (int i = 0; i < read_queries; ++i) {
        input_file.read(reinterpret_cast<char*>(temp_vec_int.data()), read_k * sizeof(int));
        for (size_t d = 0; d < read_k; d++) {
            neighbors[i][d] = (uint) (temp_vec_int[d]);
        }
    }

    // Read all the vectors
    std::vector<float> temp_vec_float(read_k);
    for (int i = 0; i < read_queries; ++i) {
        input_file.read(reinterpret_cast<char*>(temp_vec_float.data()), read_k * sizeof(float));
        for (size_t d = 0; d < read_k; d++) {
            distances[i][d] = (float) (temp_vec_float[d]);
        }
    }

    // trimming to just top k
    if (k > 0) {
        for (int i = 0; i < read_queries; i++) {
            neighbors[i].resize(k);
        }
    }

    input_file.close();
    return neighbors;
}

};  // namespace Datasets