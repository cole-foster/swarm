#pragma once
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <queue>
#include <string>
#include <thread>
#include <vector>
#include <functional>

#include "GraphHierarchy/distances.h"
#include "GraphHierarchy/utils.hpp"

typedef unsigned uint;
class Skeleton {
   public:
    Skeleton() {};
    Skeleton(float*& data_pointer, uint const dimension, uint const dataset_size, distances::SpaceInterface<float>* s) {
        data_pointer_ = data_pointer;
        dimension_ = (size_t)dimension;
        dataset_size_ = dataset_size;

        // using the distance function from hnswlib
        space_ = s;
        distFunc_ = s->get_dist_func();
        distFuncParam_ = s->get_dist_func_param();

        srand(3);
    }
    ~Skeleton() {};

    // dataset information
    float* data_pointer_;
    size_t dimension_ = 0;  // size_t because N*dimension can be greater than limit of uint
    uint dataset_size_ = 0;

    // distances
    distances::SpaceInterface<float>* space_;
    DISTFUNC<float> distFunc_;
    void* distFuncParam_{nullptr};

    // distance computations
    float* getIndexDataPointer(uint index) const { return (data_pointer_ + (size_t)index * dimension_); }
    float compute_distance(float* index1_ptr, float* index2_ptr) const {
        return distFunc_(index1_ptr, index2_ptr, distFuncParam_);
    }
    float compute_distance(float* index1_ptr, uint index2) const {
        return distFunc_(index1_ptr, getIndexDataPointer(index2), distFuncParam_);
    }
    float compute_distance(uint index1, float* index2_ptr) const {
        return distFunc_(getIndexDataPointer(index1), index2_ptr, distFuncParam_);
    }
    float compute_distance(uint index1, uint index2) const {
        return distFunc_(getIndexDataPointer(index1), getIndexDataPointer(index2), distFuncParam_);
    }
};