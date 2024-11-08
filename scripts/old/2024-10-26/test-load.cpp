#include <iostream>
#include <fstream>
#include <vector>

std::vector<std::vector<float>> read_fbin(const std::string& filename) {
    std::ifstream input_file(filename, std::ios::binary);
    if (!input_file.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }

    // Read the dataset size (first 4 bytes, i.e., an int)
    int num_vectors;
    input_file.read(reinterpret_cast<char*>(&num_vectors), sizeof(int));

    // Read the dimension (first 4 bytes, i.e., an int)
    int dimension;
    input_file.read(reinterpret_cast<char*>(&dimension), sizeof(int));

    // Get the file size to determine how many vectors are in the file
    input_file.seekg(0, std::ios::end);
    size_t file_size = input_file.tellg();
    input_file.seekg(2*sizeof(int), std::ios::beg);  // Go back to just after the dimension
    if (num_vectors != (file_size) / (dimension * sizeof(float))) {
        throw std::runtime_error("Incorrect num vectors / filesize");
    }

    // Create a container for the vectors
    std::vector<std::vector<float>> vectors(num_vectors, std::vector<float>(dimension));

    // Read all the vectors
    for (size_t i = 0; i < num_vectors; ++i) {
        input_file.read(reinterpret_cast<char*>(vectors[i].data()), dimension * sizeof(float));
    }

    input_file.close();
    return vectors;
}

void read_fbin(const std::string& filename, float*& data_pointer, size_t& dimension, size_t& dataset_size) {
    printf("Fetching dataset: %s\n", filename.c_str());

    std::ifstream input_file(filename, std::ios::binary);
    if (!input_file.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }

    // Read the dataset size (first 4 bytes, i.e., an int)
    int read_num_vectors;
    input_file.read(reinterpret_cast<char*>(&read_num_vectors), sizeof(int));
    dataset_size = (size_t) read_num_vectors;
    printf(" * N = %u\n", dataset_size);

    // Read the dimension (first 4 bytes, i.e., an int)
    int read_dimension;
    input_file.read(reinterpret_cast<char*>(&read_dimension), sizeof(int));
    dimension = (size_t) read_dimension;
    printf(" * D = %u\n", dimension);

    // Get the file size to determine how many vectors are in the file
    input_file.seekg(0, std::ios::end);
    size_t file_size = input_file.tellg();
    input_file.seekg(2*sizeof(int), std::ios::beg);  // Go back to just after the dimension
    if (dataset_size != (file_size) / (dimension * sizeof(float))) {
        throw std::runtime_error("Incorrect num vectors / filesize");
    }

    // Create a container for the vectors
    data_pointer = new float[(size_t) dataset_size * (size_t) dimension];

    // Read all the vectors
    for (size_t i = 0; i < dataset_size; ++i) {
        input_file.read(reinterpret_cast<char*>(data_pointer + i*dimension), dimension * sizeof(float));
    }

    input_file.close();
    return;
}

void read_u8bin(const std::string& filename, float*& data_pointer, size_t& dimension, size_t& dataset_size) {
    printf("Fetching dataset: %s\n", filename.c_str());

    std::ifstream input_file(filename, std::ios::binary);
    if (!input_file.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }

    // Read the dataset size (first 4 bytes, i.e., an int)
    int read_num_vectors;
    input_file.read(reinterpret_cast<char*>(&read_num_vectors), sizeof(int));
    dataset_size = (size_t) read_num_vectors;
    printf(" * N = %u\n", dataset_size);

    // Read the dimension (first 4 bytes, i.e., an int)
    int read_dimension;
    input_file.read(reinterpret_cast<char*>(&read_dimension), sizeof(int));
    dimension = (size_t) read_dimension;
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




int main() {
    std::string filename = "/users/cfoste18/scratch/datasets/bigann/base.1B.u8bin.crop_nb_10000000";
    // std::string filename = "/users/cfoste18/scratch/datasets/deep1b/base.1B.fbin.crop_nb_10000000";

    size_t dimension;
    size_t dataset_size;
    float* data_pointer = nullptr;
    
    try {
        // auto vectors = read_fbin(fbin_file);
        read_u8bin(filename, data_pointer, dimension, dataset_size);

        std::cout << "Number of vectors: " << dataset_size << std::endl;
        std::cout << "Dimension of each vector: " << dimension << std::endl;

        // Optionally, print some values
        uint i = 0;
        for (int d = 0; d < dimension; d++) {
            std::cout << data_pointer[i*dimension + d] << " ";  // Print first vector
        }
        std::cout << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
    }


    if (data_pointer) delete[] data_pointer;
    return 0;
}