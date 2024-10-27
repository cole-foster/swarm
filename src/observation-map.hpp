#pragma once
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <queue>
#include <string>
#include <thread>
#include <vector>
#include <functional>

#include "skeleton.hpp"

namespace ObservationMap {
typedef unsigned uint;
    
struct Level {
    size_t num_pivots_{0};
    std::vector<uint> pivots_{};
    std::unordered_map<uint, uint> map_{};
    std::vector<std::vector<uint>> partitions_{};
    std::vector<std::vector<uint>> graph_{};

    void add_pivot(uint const pivot) {
        size_t idx = num_pivots_;
        num_pivots_++;
        pivots_.push_back(pivot);
        map_[pivot] = idx;
    }
    void initialize_partitions() { partitions_.resize(num_pivots_); }
    void initialize_graph() { graph_.resize(num_pivots_); }
    void set_neighbors(uint const pivot, std::vector<uint> const& neighbors) { graph_[map_.at(pivot)] = neighbors; }
    void add_member(uint const pivot, uint const member) { partitions_[map_.at(pivot)].push_back(member); }
    std::vector<uint> const& get_neighbors(uint pivot) const { return graph_[map_.at(pivot)]; }
    std::vector<uint> const& get_partition(uint pivot) const { return partitions_[map_.at(pivot)]; }
};

struct Graph {
    std::vector<std::vector<uint>> graph_;

    Graph(){};
    ~Graph(){};

    void set_neighbors(uint node, std::vector<uint> const& neighbors) {
        graph_[node] = neighbors;
    }
    std::vector<uint> const& get_neighbors(uint node) {
        return graph_[node];
    }
    size_t get_num_neighbors(uint node) const {
        return graph_[node].size();
    }

    void print_graph_stats() {
        printf("  - printing graph statistics...\n");
        size_t num_nodes = graph_.size();
        printf("    |> number of nodes: %u\n", num_nodes);

        // - get the average degree
        size_t num_edges = 0.0f;
        size_t min_degree = 1000000;
        size_t max_degree = 0;
        for (uint node = 0; node < num_nodes; node++) {
            size_t num_neighbors = get_num_neighbors(node);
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


class ObservationMap : public Skeleton {
   public:
    ObservationMap() {};
    ObservationMap(float*& data_pointer, uint const dimension, uint const dataset_size,
                   distances::SpaceInterface<float>* s) {
        data_pointer_ = data_pointer;
        dimension_ = (size_t)dimension;
        dataset_size_ = dataset_size;

        // using the distance function from hnswlib
        space_ = s;
        distFunc_ = s->get_dist_func();
        distFuncParam_ = s->get_dist_func_param();

        visited_list_pool_ = std::unique_ptr<VisitedListPool>(new VisitedListPool(1, dataset_size_));
        srand(3);
    }
    ~ObservationMap() {};

    // hierarchy
    std::vector<Level> hierarchy_{};
    int random_seed_ = 0;
    int num_levels_{0};
    std::default_random_engine level_generator_;

    // stats
    std::chrono::high_resolution_clock::time_point tStart, tEnd;
    std::chrono::high_resolution_clock::time_point tStart1, tEnd1;

/*
|=======================================================================================================================
||
||
||                          HIERARCHY
||
||
|=======================================================================================================================
*/

    // the level generator
    int getRandomLevel(double reverse_size) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double r = -log(distribution(level_generator_)) * reverse_size;
        return (int)r;
    }

    // initialize the hierarchy
    void initialize_hierarchy(int const scaling, int num_levels = 0) {
        hierarchy_.clear();

        // estimate the number of levels
        num_levels_ = num_levels;
        if (num_levels_ <= 0) {
            double start_value = (double) dataset_size_;
            while (start_value >= 10) {
                num_levels_++;
                start_value /= (double)scaling;
            }
            hierarchy_.resize(num_levels_ - 1);
        }
        hierarchy_.resize(num_levels_ - 1);
        printf(" * Number of levels: %d\n", num_levels_);

        // select pivots probabilistically on each level, same as hnsw
        double mult = 1 / log((double)scaling);
        level_generator_.seed(random_seed_);
        for (uint index = 0; index < dataset_size_; index++) {
            int level_assignment = getRandomLevel(mult);  // 0 as bottom, anything greater is top
            if (level_assignment > num_levels_ - 1) level_assignment = num_levels_ - 1;

            // add to each level
            // want top to be level 0, bottom to be level num_levels_-1
            for (int l = 1; l <= level_assignment; l++) {
                int level_of_interest = num_levels_ - l - 1;
                hierarchy_[level_of_interest].add_pivot(index);
            }
        }
        for (int l = 0; l < hierarchy_.size(); l++) {
            printf("    - %d --> %u\n", l, (uint)hierarchy_[l].num_pivots_);
        }
        printf("    - %d --> %u (bottom)\n", num_levels_ - 1, dataset_size_);

        fflush(stdout);
        return;
    }

/*
|=======================================================================================================================
||
||
||                          PARTITIONING
||
||
|=======================================================================================================================
*/


    // Hierarchical partitioning for search time
    void partition_2L(int const scaling) {
        printf("|> Creating 2-Layer hierarchical partitioning...\n");
        fflush(stdout);
        tStart1 = std::chrono::high_resolution_clock::now();

        // initilaize the hierarchy, 2 layer
        initialize_hierarchy(scaling, 2);

        //> Assign each point to their closest observer
        hierarchy_[0].initialize_partitions();
        size_t num_pivots = hierarchy_[0].num_pivots_;
        printf(" * Partitioning %u points to %u pivots\n", dataset_size_, num_pivots);
        fflush(stdout);

        //> Find the closest pivot to each node
        std::vector<uint> pivot_assignments(dataset_size_);
#pragma omp parallel for
        for (uint node = 0; node < dataset_size_; node++) {
            uint closest_pivot;
            float closest_dist = HUGE_VAL;

            for (uint pivot : hierarchy_[0].pivots_) {
                float const dist = compute_distance(node, pivot);
                if (dist < closest_dist) {
                    closest_dist = dist;
                    closest_pivot = pivot;
                }
            }

            // - record the closest coarse pivot found (thread safe)
            pivot_assignments[node] = closest_pivot;
        }

        //> Assign each node for the partitioning!
        for (uint node = 0; node < dataset_size_; node++) {
            uint parent = pivot_assignments[node];
            hierarchy_[0].add_member(parent, node);
        }

        tEnd1 = std::chrono::high_resolution_clock::now();
        double time_partition = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd1 - tStart1).count();
        printf(" * Total Hierarchical Partitioning Time (s): %.4f\n", time_partition);
        fflush(stdout);
        return;
    }

    // Hierarchical partitioning for search time
    void partition_2L_enlarge(int scaling, float val) {
        printf("|> Creating 2-Layer hierarchical partitioning with enlarged regions...\n");
        fflush(stdout);
        tStart1 = std::chrono::high_resolution_clock::now();

        // initilaize the hierarchy, 2 layer
        initialize_hierarchy(scaling, 2);

        //> Assign each point to their closest observer
        hierarchy_[0].initialize_partitions();
        size_t num_pivots = hierarchy_[0].num_pivots_;
        printf(" * Partitioning %u points to %u pivots\n", dataset_size_, num_pivots);
        fflush(stdout);

        //> Find the closest pivot to each node
        #pragma omp parallel for
        for (uint node = 0; node < dataset_size_; node++) {
            uint closest_pivot;
            float closest_dist = HUGE_VAL;

            std::vector<std::pair<float, uint>> all_dist;
            for (uint pivot : hierarchy_[0].pivots_) {
                float const dist = compute_distance(node, pivot);
                all_dist.emplace_back(dist, pivot);
                if (dist < closest_dist) {
                    closest_dist = dist;
                    closest_pivot = pivot;
                }
            }

            // collect all assigned to
            std::vector<uint> assign_list;
            for (auto res : all_dist) {
                float dist2 = res.first;
                uint pivot = res.second;
                if (dist2 * val < closest_dist) {
                    assign_list.push_back(pivot);
                }
            }
            if (assign_list.empty()) assign_list.push_back(closest_pivot);

            #pragma omp critical 
            {
                for (uint pivot : assign_list) {
                    hierarchy_[0].add_member(pivot, node);
                }
            }
        }
        tEnd1 = std::chrono::high_resolution_clock::now();
        double time_partition = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd1 - tStart1).count();
        printf(" * Total Hierarchical Partitioning Time (s): %.4f\n", time_partition);
        fflush(stdout);

        // count the total size of partitions
        size_t cover_count = 0;
        for (uint pivot : hierarchy_[0].pivots_) {
            cover_count += hierarchy_[0].get_partition(pivot).size();
        }
        printf(" * N: %u\n", dataset_size_);
        printf(" * Total partition size: %u\n", cover_count);
        printf(" * average_assignments: %.2f\n",  (double) cover_count / (double) dataset_size_);
        return;
    }

    // Hierarchical partitioning for search time
    void partition_2L_given(std::vector<std::vector<uint>> const& given_graph, float val) {
        printf("|> Creating 2-Layer hierarchical partitioning with given nearby observers\n");
        fflush(stdout);
        tStart1 = std::chrono::high_resolution_clock::now();

        //> Assign each point to their closest observer
        hierarchy_[0].initialize_partitions();
        size_t num_pivots = hierarchy_[0].num_pivots_;
        printf(" * Partitioning %u points to %u pivots\n", dataset_size_, num_pivots);
        fflush(stdout);

        // #pragma omp parallel for
        for (uint element = 0; element < dataset_size_; element++) {

            // compute all distances and collect closest pivot
            uint closest_pivot = 3;
            float closest_dist = HUGE_VAL;
            std::vector<std::pair<float, uint>> all_dist;
            for (uint pivot : given_graph[element]) {
                float const dist = compute_distance(element, pivot);
                all_dist.emplace_back(dist, pivot);
                if (dist < closest_dist) {
                    closest_dist = dist;
                    closest_pivot = pivot;
                }
            }

            // collect all assigned to
            std::vector<uint> assign_list;
            for (auto res : all_dist) {
                float dist2 = res.first;
                uint pivot = res.second;
                if (dist2 * val < closest_dist) {
                    assign_list.push_back(pivot);
                }
            }
            if (assign_list.empty()) assign_list.push_back(closest_pivot);

            // assign to partitioning
            #pragma omp critical 
            {
                for (uint pivot : assign_list) {
                    hierarchy_[0].add_member(pivot, element);
                }
            }
        }
        tEnd1 = std::chrono::high_resolution_clock::now();
        double time_partition = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd1 - tStart1).count();
        printf(" * Total Hierarchical Partitioning Time (s): %.4f\n", time_partition);
        fflush(stdout);

        // count the total size of partitions
        size_t cover_count = 0;
        for (uint pivot : hierarchy_[0].pivots_) {
            cover_count += hierarchy_[0].get_partition(pivot).size();
        }
        printf(" * N: %u\n", dataset_size_);
        printf(" * Total partition size: %u\n", cover_count);
        printf(" * average_assignments: %.2f\n",  (double) cover_count / (double) dataset_size_);
        return;
    }


/*
|=======================================================================================================================
||
||
||                          GRAPHS
||
||
|=======================================================================================================================
*/
    Graph graph_;
    std::unique_ptr<VisitedListPool> visited_list_pool_{nullptr};

    // performing beam search on a graph on a specific layer
    int beam_size_ = 1;
    std::priority_queue<std::pair<float, uint>> beam_search(float* query_ptr, uint start_node, int beam_size) {
        VisitedList* vl = visited_list_pool_->getFreeVisitedList();
        vl_type* visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        // initialize with a good starting point by sampling random points in the dataset
        std::priority_queue<std::pair<float, uint>> topCandidates;  // top k points found (largest first)
        topCandidates.emplace(compute_distance(query_ptr, start_node), start_node);
        metrics_dist_current++;

        float lower_bound = topCandidates.top().first;  // distance to kth neighbor
        visited_array[start_node] = visited_array_tag;

        // initialize candidate set top starting points
        std::priority_queue<std::pair<float, uint>> candidateSet;  // points to explore (smallest first)
        candidateSet.emplace(-topCandidates.top().first, topCandidates.top().second);

        //> Perform the beam search loop
        while (!candidateSet.empty()) {
            uint const candidate_node = candidateSet.top().second;
            float const candidate_distance = -candidateSet.top().first;
            candidateSet.pop();

            // if we have explored all points in our beam, stop
            if (candidate_distance > lower_bound && topCandidates.size() >= beam_size) break;

            // iterate through node neighbors
            std::vector<uint> const& neighbors = graph_.get_neighbors(candidate_node);
            for (uint i = 0; i < (uint) neighbors.size(); i++) {
                uint const neighbor_node = neighbors[i];
                if (visited_array[neighbor_node] == visited_array_tag) continue;
                visited_array[neighbor_node] = visited_array_tag;

                // add to beam if closer than some point in the beam, or beam not yet full
                float const dist = compute_distance(query_ptr, neighbor_node);
                metrics_dist_current++;

                if (dist <= lower_bound || topCandidates.size() < beam_size) {
                    candidateSet.emplace(-dist, neighbor_node);

                    // update beam
                    topCandidates.emplace(dist, neighbor_node);
                    if (topCandidates.size() > beam_size) topCandidates.pop();
                    lower_bound = topCandidates.top().first;
                }
            }
        }

        visited_list_pool_->releaseVisitedList(vl);
        return topCandidates;
    }

/*
|=======================================================================================================================
||
||
||                          SA-TREE
||
||
|=======================================================================================================================
*/

    void build_ep_monotonicity_radius(float rad) {
        graph_.graph_.clear();
        graph_.graph_.resize(dataset_size_);

        // #pragma omp parallel
        {
            std::vector<std::vector<uint>> graph_local(dataset_size_);

            // #pragma omp for
            for (uint pivot : hierarchy_[0].pivots_) {

                // define neighborhood
                std::vector<uint> neighborhood;
                for (uint element = 0; element < dataset_size_; element++) {
                    float dist = compute_distance(pivot, element);
                    if (dist <= rad)
                        neighborhood.push_back(element);
                }

                // create entry point monotonicity
                recursive_monotonicity(pivot, neighborhood, graph_local); 

                // update graph links
                // #pragma omp critical
                // {
                //     for (uint element = 0; element < dataset_size_; element++) {
                //         std::vector<uint> const& neighbors_to_add = graph_local[element];
                //         if (neighbors_to_add.size() <= 0) continue;
                //         std::vector<uint> const& current_neighbors = graph_.get_neighbors(element);
                //         if (current_neighbors.size() <= 0) {
                //             graph_.set_neighbors(element, neighbors_to_add);
                //         } else {
                //             std::unordered_set<uint> nset(current_neighbors.begin(), current_neighbors.end());
                //             nset.insert(neighbors_to_add.begin(),neighbors_to_add.end());
                //             std::vector<uint> ntemp(nset.begin(), nset.end());
                //             graph_.set_neighbors(element, ntemp);
                //         }
                //     }
                // }
                // graph_local = graph_.graph_;
            }
            for (uint element = 0; element < dataset_size_; element++) {
                graph_.set_neighbors(element, graph_local[element]);
            }

        }

        graph_.print_graph_stats();
    }


    void build_partition_ep_monotonicity() {
        graph_.graph_.clear();
        graph_.graph_.resize(dataset_size_);

        #pragma omp parallel for
        for (uint pivot : hierarchy_[0].pivots_) {
            std::vector<std::vector<uint>> graph_local(dataset_size_);
            recursive_monotonicity(pivot, hierarchy_[0].get_partition(pivot), graph_local); 

            #pragma omp critical
            {
                for (uint element = 0; element < dataset_size_; element++) {
                    std::vector<uint> const& neighbors_to_add = graph_local[element];
                    if (neighbors_to_add.size() > 0) {
                        std::vector<uint> const& current_neighbors = graph_.get_neighbors(element);
                        if (current_neighbors.size() == 0) {
                            graph_.set_neighbors(element, neighbors_to_add);
                        } else {
                            std::unordered_set<uint> nset(current_neighbors.begin(), current_neighbors.end());
                            nset.insert(neighbors_to_add.begin(),neighbors_to_add.end());
                            std::vector<uint> ntemp(nset.begin(), nset.end());
                            graph_.set_neighbors(element, ntemp);
                        }
                    }
                }
            }
        }

        graph_.print_graph_stats();
    }

    void build_partition_hsp() {
        graph_.graph_.clear();
        graph_.graph_.resize(dataset_size_);

        #pragma omp parallel for
        for (uint pivot : hierarchy_[0].pivots_) {
            std::vector<std::vector<uint>> graph_local(dataset_size_);
            std::vector<uint> const& temp_set = hierarchy_[0].get_partition(pivot);

            // find hsp neighbors of each
            for (uint element : temp_set) {
                HSPTest(element, temp_set, graph_local[element]);
            }

            #pragma omp critical
            {
                for (uint element = 0; element < dataset_size_; element++) {
                    std::vector<uint> const& neighbors_to_add = graph_local[element];
                    if (neighbors_to_add.size() > 0) {
                        std::vector<uint> const& current_neighbors = graph_.get_neighbors(element);
                        if (current_neighbors.size() == 0) {
                            graph_.set_neighbors(element, neighbors_to_add);
                        } else {
                            std::unordered_set<uint> nset(current_neighbors.begin(), current_neighbors.end());
                            nset.insert(neighbors_to_add.begin(),neighbors_to_add.end());
                            std::vector<uint> ntemp(nset.begin(), nset.end());
                            graph_.set_neighbors(element, ntemp);
                        }
                    }
                }
            }
        }

        graph_.print_graph_stats();
    }

    // update the bottom layer grpah for entry-point monotonicity
    void recursive_monotonicity(uint const root, std::vector<uint> const& set, std::vector<std::vector<uint>>& graph_local) {

        // find hsp neighbors of root
        std::vector<uint> neighbors = graph_local[root];
        HSPTest(root, set, neighbors);
        graph_local[root] = neighbors;

        // partition each member of set to closer neighbor
        std::vector<std::vector<uint>> neighbors_partitions(neighbors.size());
        for (uint member : set) {
            if (member == root) continue;

            // find the closest neighbor
            uint closestNeighbor_idx;
            float closestNeighborDistance = HUGE_VAL;
            for (size_t it = 0; it < neighbors.size(); it++) {
                uint neighbor = neighbors[it];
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
        for (size_t it = 0; it < neighbors.size(); it++) {
            uint const neighbor = neighbors[it];
            if (neighbors_partitions[it].size() > 1) {
                recursive_monotonicity(neighbor, neighbors_partitions[it], graph_local);
            }
        }
        return;
    }

   



/*
|=======================================================================================================================
||
||
||                          SEARCHING BRUTE FORCE
||
||
|=======================================================================================================================
*/

    std::pair<float,uint> search_brute_force(float* query_ptr) {

        std::priority_queue<std::pair<float, uint>> top_results;
        for (uint element = 0; element < dataset_size_; element++) {
            float dist = compute_distance(query_ptr, element);
            if (top_results.size() < 1 || dist <= top_results.top().first) {
                top_results.emplace(dist, element);
                if (top_results.size() > 1) top_results.pop();
            }
        }

        // collect the result
        while (top_results.size() > 1) top_results.pop();
        return top_results.top();
    }

    std::vector<uint> search_brute_force_level(float* query_ptr, int k = 1, int level = -1) {
        std::vector<uint> neighbors(k);
        if (level < 0) level = (num_levels_ - 2);
        if (level < 0 || level > num_levels_) std::runtime_error("issue with level");
        if (hierarchy_[level].num_pivots_ == 0) return neighbors;

        std::priority_queue<std::pair<float, uint>> top_results;
        for (uint pivot : hierarchy_[level].pivots_) {
            float dist = compute_distance(query_ptr, pivot);
            if (top_results.size() < k || dist <= top_results.top().first) {
                top_results.emplace(dist, pivot);
                if (top_results.size() > k) top_results.pop();
            }
        }

        // collect the result
        while (top_results.size() > k) top_results.pop();
        for (int i = k - 1; i >= 0; i--) {
            neighbors[i] = top_results.top().second;
            top_results.pop();
        }
        return neighbors;
    }

/*
|=======================================================================================================================
||
||
||                          SEARCH TESTS
||
||
|=======================================================================================================================
*/

    size_t metrics_dist_current {0};
    std::vector<double> metrics_eval_vec_time;
    std::vector<size_t> metrics_eval_vec_distances;

    // given closest observer
    std::pair<float,uint> search_VR(float* query_ptr, uint observer) {
        std::pair<float,uint> result;

        // search the closest domain of the closest observer (given)
        tStart = std::chrono::high_resolution_clock::now();
        std::priority_queue<std::pair<float, uint>> top_elements;
        std::vector<uint> const& pivot_domain = hierarchy_[0].get_partition(observer);
        for (uint element : pivot_domain) {
            float dist = compute_distance(query_ptr, element);
            if (top_elements.size() < 1 || dist <= top_elements.top().first) {
                top_elements.emplace(dist, element);
                if (top_elements.size() > 1) top_elements.pop();
            }
        }
        tEnd = std::chrono::high_resolution_clock::now();
        double ttime = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();
        metrics_eval_vec_time.push_back(ttime);
        metrics_eval_vec_distances.push_back(pivot_domain.size());

        // collect the result
        while (top_elements.size() > 1) top_elements.pop();
        return top_elements.top();
    }

    // given closest observer
    std::pair<float,uint> search_graph(float* query_ptr, uint observer) {
        std::pair<float,uint> result;

        metrics_dist_current = 0;

        // search the closest domain of the closest observer (given)
        tStart = std::chrono::high_resolution_clock::now();
        int beam_size = beam_size_;
        std::priority_queue<std::pair<float, uint>> top_elements = beam_search(query_ptr, observer, beam_size);
        tEnd = std::chrono::high_resolution_clock::now();
        double ttime = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();
        metrics_eval_vec_time.push_back(ttime);
        metrics_eval_vec_distances.push_back(metrics_dist_current);

        // collect the result
        while (top_elements.size() > 1) top_elements.pop();
        return top_elements.top();
    }


};
};