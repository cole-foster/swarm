#include <iostream>
#include "../utils/datasets.hpp"


int main() {
    float* data_pointer;
    float* test_pointer;
    uint dimension; 
    uint dataset_size;
    uint testset_size;
    std::vector<std::vector<uint>> knn_gt;
    int k = 10;

    Datasets::glove(data_pointer, dimension, dataset_size, test_pointer, testset_size, knn_gt, k);

    for (uint i = 0; i < 10; i++) {
        for (uint kk = 0; kk < 10; kk++) {
            printf("%u,",knn_gt[i][kk]);
        }
        printf("\n");
    }


    delete data_pointer;
    delete test_pointer;
    return 0;
}
