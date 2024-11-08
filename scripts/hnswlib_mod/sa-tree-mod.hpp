#pragma once
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <queue>
#include <string>
#include <thread>
#include <vector>
#include <functional>

#include "hnswalg.h"


// Modified to use HNSWLIB distances to avoid conflict

namespace SATree {
typedef unsigned uint;

template<typename MTYPE>
using DISTFUNC = MTYPE(*)(const void *, const void *, const void *);

class Skeleton {
   public:
    Skeleton() {};
    Skeleton(float*& data_pointer, uint const dimension, uint const dataset_size, hnswlib::SpaceInterface<float>* s) {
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
    hnswlib::SpaceInterface<float>* space_;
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

struct Graph {
    Graph(std::vector<uint> const& indices) {
        num_nodes_ = indices.size();
        graph_.resize(num_nodes_);

        // initialize map... access neighbors by true dataset index, refer to index within this graph
        map_indices_.reserve(num_nodes_);
        for (uint idx = 0; idx < num_nodes_; idx++) {
            uint element = indices[idx];
            map_indices_[element] = idx;
        }
    };
    ~Graph(){};

    size_t num_nodes_ {0};
    std::vector<std::vector<uint>> graph_ {};
    std::unordered_map<uint,uint> map_indices_ {};

    void set_neighbors(uint node, std::vector<uint> const& neighbors) {
        graph_[map_indices_.at(node)] = neighbors;
    }
    std::vector<uint> const& get_neighbors(uint node) const {
        return graph_[map_indices_.at(node)];
    }
    size_t get_num_neighbors(uint node) const {
        return graph_[map_indices_.at(node)].size();
    }

    void print_graph_stats() {
        printf(" * printing graph statistics...\n");
        size_t num_nodes = graph_.size();
        printf("    |> number of nodes: %u\n", num_nodes);

        // - get the average degree
        size_t num_edges = 0.0f;
        size_t min_degree = 1000000;
        size_t max_degree = 0;
        for (uint node = 0; node < num_nodes; node++) {
            size_t num_neighbors = graph_[node].size();
            num_edges += num_neighbors;
            if (num_neighbors < min_degree) min_degree = num_neighbors;
            if (num_neighbors > max_degree) max_degree = num_neighbors;
        }
        printf("    |> number of edges: %lu\n", num_edges);
        double ave_degree = (double)num_edges / (double) num_nodes;
        printf("    |> average degree: %.2f\n", ave_degree);
        printf("    |> min degree: %d\n", (int)min_degree);
        printf("    |> max degree: %d\n", (int)max_degree);
        printf("    |> (ave/min/max): %.2f, %d, %d\n", ave_degree, min_degree, max_degree);
        fflush(stdout);
        return;
    }
};

class SATree : public Skeleton {
   public:
    SATree() {};
    SATree(float*& data_pointer, uint const dimension, uint const dataset_size,
                   hnswlib::SpaceInterface<float>* s) {
        data_pointer_ = data_pointer;
        dimension_ = (size_t)dimension;
        dataset_size_ = dataset_size;

        // using the distance function from hnswlib
        space_ = s;
        distFunc_ = s->get_dist_func();
        distFuncParam_ = s->get_dist_func_param();
        srand(3);
    }
    ~SATree() {
        if (graph_) delete graph_;
    };

    Graph* graph_ {nullptr};
    uint root_node_ = 0;
    std::unordered_map<uint,uint> indices_map_;
    bool verbose_ = false;

    int random_seed_ = 0;
    std::default_random_engine level_generator_;

    // stats
    std::chrono::high_resolution_clock::time_point tStart, tEnd;
    std::chrono::high_resolution_clock::time_point tStart1, tEnd1;

/*
|=======================================================================================================================
||
||
||                          SAMPLING THE DATASET
||
||
|=======================================================================================================================
*/

    // the level generator, borrowed from hnsw
    int getRandomLevel(double reverse_size) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double r = -log(distribution(level_generator_)) * reverse_size;
        return (int) r;
    }

    // select
    void sample_dataset(int scaling, std::vector<uint>& samples) {
        samples.clear();
        samples.reserve((size_t) ((double) dataset_size_ / (double) scaling));
        if (verbose_) printf(" * sampling dataset by scaling factor: %d\n", scaling);

        // select pivots probabilistically on each level, same as hnsw
        double mult = 1 / log((double) scaling);
        level_generator_.seed(random_seed_);
        for (uint index = 0; index < dataset_size_; index++) {
            int level_assignment = getRandomLevel(mult);  // 0 as bottom, anything greater is top
            if (level_assignment > 0) {
                samples.push_back(index);
            }
        }

        if (verbose_) printf("   - N=%u\n", dataset_size_);
        if (verbose_) printf("   - s=%d\n", scaling);
        if (verbose_) printf("   - num_samples=%u\n", samples.size());
        return;
    }

/*
|=======================================================================================================================
||
||
||                          SA TREE CONSTRUCTION
||
||
|=======================================================================================================================
*/


    // construct the SA-Tree
    // essentially, just a monotonic path from the root node to all indices
    std::vector<uint> indices_;
    void build_sample(int scaling = 0) {
        if (verbose_) printf("Just sampling pivots from the dataset\n");

        // Use the full dataset or sample the dataset
        if (scaling > 1) {
            sample_dataset(scaling, indices_);
        } else {
            if (verbose_) printf(" * creating on full dataset\n");
            indices_.resize(dataset_size_);
            std::iota(indices_.begin(), indices_.end(), 0);
        }

        // shuffle the indices 
        if (verbose_) printf(" * shuffling dataset indices\n");
        std::mt19937 rng(random_seed_*7);
        std::shuffle(indices_.begin(), indices_.end(), rng);  // shuffle the indices
        if (verbose_) printf(" * done!! \n");
        return;
    }

    // construct the SA-Tree
    // essentially, just a monotonic path from the root node to all indices
    void build(int scaling = 0) {
        if (verbose_) printf("Building the SA-Tree\n");

        // Use the full dataset or sample the dataset
        std::vector<uint> indices;
        if (scaling > 1) {
            sample_dataset(scaling, indices);
        } else {
            if (verbose_) printf(" * creating on full dataset\n");
            indices.resize(dataset_size_);
            std::iota(indices.begin(), indices.end(), 0);
        }

        // shuffle the indices 
        if (verbose_) printf(" * shuffling dataset indices\n");
        std::mt19937 rng(random_seed_*7);
        std::shuffle(indices.begin(), indices.end(), rng);  // shuffle the indices
        root_node_ = indices[0];
        if (verbose_) printf(" * root_node_ = %u\n", root_node_);

        // recursively construct the sa-tree
        if (verbose_) printf(" * building the sa-tree on the indices... \n");
        graph_ = new Graph(indices);
        recursive_monotonicity(root_node_, indices);
        if (verbose_) graph_->print_graph_stats();
        if (verbose_) printf(" * done!! \n");
        return;
    }



    // update the bottom layer grpah for entry-point monotonicity
    void recursive_monotonicity(uint root, std::vector<uint> const& set) {

        // find hsp neighbors of root node
        std::vector<uint> root_neighbors{};
        HSPTest(root, set, root_neighbors);
        graph_->set_neighbors(root, root_neighbors); // adjust: need to 

        // partition each member of set to the closest neighbor
        std::vector<std::vector<uint>> neighbors_partitions(root_neighbors.size());
        for (uint member : set) {
            if (member == root) continue;

            // find the closest neighbor
            uint closestNeighbor_idx;
            float closestNeighborDistance = HUGE_VAL;
            for (size_t it = 0; it < root_neighbors.size(); it++) {
                uint neighbor = root_neighbors[it];
                float dist = compute_distance(member, neighbor);
                if (dist < closestNeighborDistance) {
                    closestNeighborDistance = dist;
                    closestNeighbor_idx = it;
                }
            }

            // assign to closest
            neighbors_partitions[closestNeighbor_idx].push_back(member);
        }

        // now, recursively perform this monotonciity for each neighbor
        for (size_t it = 0; it < root_neighbors.size(); it++) {
            uint const neighbor = root_neighbors[it];
            if (neighbors_partitions[it].size() > 1) {
                recursive_monotonicity(neighbor, neighbors_partitions[it]);
            }
        }

        return;
    }

    // perform the hsp test to get the hsp neighbors of the node
    void HSPTest(uint query, std::vector<uint> const& set, std::vector<uint>& neighbors) const {
        float* queryPtr = getIndexDataPointer(query);

        // - initialize the active list A
        std::vector<std::pair<float, uint>> active_list{};
        active_list.reserve(set.size());

        // - initialize the list with all points and distances, find nearest neighbor
        uint index1;
        float distance_Q1 = HUGE_VAL;
        for (uint index : set) {
            if (index == query) continue;
            float const distance = compute_distance(queryPtr, getIndexDataPointer(index));
            if (distance < distance_Q1) {
                distance_Q1 = distance;
                index1 = index;
            }
            active_list.emplace_back(distance, index);
        }

        // - perform the hsp loop
        while (active_list.size() > 0) {

            // - next neighbor as closest valid point
            neighbors.push_back(index1);
            float* index1_ptr = getIndexDataPointer(index1);

            // - set up for the next hsp neighbor
            uint index1_next;
            float distance_Q1_next = HUGE_VAL;

            // - initialize the active_list for next iteration
            // - make new list: push_back O(1) faster than deletion O(N)
            std::vector<std::pair<float, uint>> active_list_copy = active_list;
            active_list.clear();

            // - check each point for elimination
            for (int it2 = 0; it2 < (int)active_list_copy.size(); it2++) {
                uint const index2 = active_list_copy[it2].second;
                float const distance_Q2 = active_list_copy[it2].first;
                if (index2 == index1) continue;
                float const distance_12 = compute_distance(index1_ptr, getIndexDataPointer(index2));

                // - check the hsp inequalities: add if not satisfied
                if (distance_12 >= distance_Q2) { // distance_Q1 >= distance_Q2 || 
                    active_list.emplace_back(distance_Q2, index2);

                    // - update neighbor for next iteration
                    if (distance_Q2 < distance_Q1_next) {
                        distance_Q1_next = distance_Q2;
                        index1_next = index2;
                    }
                }
            }

            // - setup the next hsp neighbor
            index1 = index1_next;
            distance_Q1 = distance_Q1_next;
        }

        return;
    }

/*
|=======================================================================================================================
||
||
||                          SEARCHING
||
||
|=======================================================================================================================
*/
    // int search_max_neighbors_ {0};

    size_t metrics_start_dist_ {0};
    size_t metrics_distances_ {0};
    size_t metrics_hops_ {0};

    // search the sa-tree, starting from the root node
    uint search(float* query_ptr) {

        // starting node
        uint current_node = root_node_;
        float current_node_distance = compute_distance(query_ptr, current_node);
        metrics_start_dist_ += current_node_distance;
        metrics_distances_++;

        // while loop for greedy
        bool flag_changed = true;
        while (flag_changed) {
            flag_changed = false;
            metrics_hops_++;

            // get neighbors
            std::vector<uint> const& neighbors = graph_->get_neighbors(current_node);
            for (size_t it = 0; it < neighbors.size(); it++) {
                // if (search_max_neighbors_ > 0 && it >= search_max_neighbors_) break;
                uint neighbor_node = neighbors[it];
                float dist = compute_distance(query_ptr, neighbor_node);
                metrics_distances_++;

                // update greedy search
                if (dist < current_node_distance) {
                    flag_changed = true;
                    current_node_distance = dist;
                    current_node = neighbor_node;
                }
            }
        }

        return current_node;
    }

    // search the sa-tree, starting from the root node
    uint search_bruteforce(float* query_ptr) {

        uint best_node;
        float best_node_distance = HUGE_VAL;
        for (uint current_node : indices_) {
            float current_node_distance = compute_distance(query_ptr, current_node);
            if (current_node_distance < best_node_distance) {
                best_node_distance = current_node_distance;
                best_node = current_node;
            }
        }

        return best_node;
    }

};
};