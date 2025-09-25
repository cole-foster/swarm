#include <omp.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sys/stat.h>

#include <fstream>

namespace py = pybind11;

// MARK: HELPERS
inline void get_input_array_shapes(const py::buffer_info& buffer, size_t* rows, size_t* features) {
  if (buffer.ndim != 2 && buffer.ndim != 1) {
    char msg[256];
    snprintf(msg, sizeof(msg), "Input vector data wrong shape. Number of dimensions %d. Data must be a 1D or 2D array.",
             buffer.ndim);
    throw std::runtime_error(msg);
  }
  if (buffer.ndim == 2) {
    *rows = buffer.shape[0];
    *features = buffer.shape[1];
  } else {
    *rows = 1;
    *features = buffer.shape[0];
  }
}

///@brief Check if the file exists
///
///@param filename
///@return true
///@return false
///
inline bool file_exists(std::string filename) {
  struct stat buffer;
  return (stat(filename.c_str(), &buffer) == 0);
}

///@brief Load the graph from file
///
///@param graph_path
///@param graph
///
void load_graph_from_path(std::string graph_path, std::vector<std::vector<uint>>& graph) {
  std::ifstream in(graph_path, std::ios::binary);
  if (!in) throw std::runtime_error("Failed to open file for read: " + graph_path);

  /* read the header */
  size_t dataset_size;
  size_t graph_stride;
  in.read(reinterpret_cast<char*>(&dataset_size), sizeof(dataset_size));
  in.read(reinterpret_cast<char*>(&graph_stride), sizeof(graph_stride));

  /* initialize the graph */
  size_t max_degree = graph_stride - 1;
  graph.clear();
  graph.resize(dataset_size);

  /* read the graph */
  for (size_t i = 0; i < dataset_size; i++) {
    // find the number of neighbors
    uint num_neighbors;
    in.read((char*)&num_neighbors, sizeof(uint));
    graph[i].resize(num_neighbors);
    in.read((char*)graph[i].data(), num_neighbors * sizeof(uint));
  }

  if (!in) throw std::runtime_error("Error reading from file: " + graph_path);
  return;
}

// MARK: CPU
#include "swarm/cpu/swarm-cpu.hpp"  // your headers
class SwarmCPUImplementation {
 public:
  // the dataset
  const size_t dataset_size_;
  const size_t dimension_;
  size_t element_count_;

  // the space
  std::string space_name_;
  distances::SpaceInterface<float>* space_{nullptr};

  // the algorithm
  swarm::SwarmCPU* alg_{nullptr};
  size_t max_degree_;
  size_t total_threads_ = 1;

  // search parameters
  size_t k_;
  size_t beam_width_;
  size_t num_processes_ = 1;
  size_t max_iterations_ = 10000;

  // constructor!
  SwarmCPUImplementation(size_t dataset_size, size_t dimension, size_t max_degree, std::string space_name = "l2")
      : dataset_size_(dataset_size), dimension_(dimension), max_degree_(max_degree) {
    printf("Initializing SwarmCPU class...\n");
    if (space_name == "ip") {
      space_ = new distances::InnerProductSpace(dimension);
    } else if (space_name == "l2") {
      space_ = new distances::L2Space(dimension);
    } else {
      throw std::runtime_error("Space name must be ip or l2");
    }

    // initialize the index
    alg_ = new swarm::SwarmCPU(space_, dataset_size_, max_degree_);
    element_count_ = 0;
    total_threads_ = omp_get_num_procs();
  }
  ~SwarmCPUImplementation() {
    if (alg_ != nullptr) delete alg_;
    if (space_ != nullptr) delete space_;
  }

  ///@brief add items to the index, useful for not loading entire dataset in memory
  ///
  ///@param input representations of the nodes to add
  ///
  void add_items(py::object input) {
    py::array_t<float, py::array::c_style | py::array::forcecast> items(input);
    auto buffer = items.request();

    // check the dimensions of the input
    size_t num_rows, num_cols;
    get_input_array_shapes(buffer, &num_rows, &num_cols);
    if (num_cols != dimension_) throw std::runtime_error("Wrong dimensionality of the vectors");
    {
      // py::gil_scoped_release l;
      uint start_id = element_count_;
      for (uint id = 0; id < num_rows; id++) {
        uint element_id = start_id + id;
        alg_->add_point((float*)items.data(id), element_id);
      }
      element_count_ += num_rows;
    }
  }

  ///@brief Update the neighbors of a set of nodes, giving linked lists
  ///
  ///@param ids
  ///@param neighbors
  ///
  void add_neighbors(py::object input_ids, py::object input_neighbors) {
    // get the IDs
    size_t num_nodes;
    py::array_t<uint, py::array::c_style | py::array::forcecast> items_ids(input_ids);
    {
      auto buffer = items_ids.request();
      size_t tmp;
      get_input_array_shapes(buffer, &num_nodes, &tmp);
      if (tmp != 1) throw std::runtime_error("IDs should be a single-column array");
    }

    // get the neighbors
    size_t num_cols;
    py::array_t<uint, py::array::c_style | py::array::forcecast> items_neighbors(input_neighbors);
    {
      auto buffer = items_neighbors.request();
      size_t tmp;
      get_input_array_shapes(buffer, &tmp, &num_cols);
      if (tmp != num_nodes) throw std::runtime_error("IDs and neighbors should have same number of rows");
    }

    // update the neighbors
    {
      for (size_t id = 0; id < num_nodes; id++) {
        uint element_id = (uint)items_ids.data(id)[0];
        uint* neighbors_ptr = (uint*)items_neighbors.data(id);
        uint num_neighbors = neighbors_ptr[0];
        neighbors_ptr++;
        std::vector<uint> element_neighbors;
        for (uint d = 0; d < num_neighbors; d++) {
          element_neighbors.push_back(neighbors_ptr[d]);
        }
        alg_->set_neighbors(element_id, element_neighbors);
      }
    }
  }

  ///@brief Load the graph from file to the index
  ///
  ///@param path
  ///
  void load_graph(std::string path) {
    if (!file_exists(path)) {
      throw std::runtime_error("graph file not found");
    }
    std::vector<std::vector<uint>> graph;
    load_graph_from_path(path, graph);
    alg_->load_graph(graph);
    alg_->print_graph_stats();
  }

  void set_params(size_t k, size_t beam_width, size_t max_iterations) {
    k_ = k;
    beam_width_ = beam_width;
    max_iterations_ = max_iterations;
    alg_->set_search_params(k, beam_width);
  }

  ///@brief Perform search over a set of objects
  ///
  ///@param input
  ///@param k
  ///@param beam_size
  ///@param num_hops
  ///@return py::object
  ///
  py::object search(py::object input_queries) {
    // fetch the queries
    size_t num_queries = 0;
    py::array_t<float, py::array::c_style | py::array::forcecast> items_queries(input_queries);
    {
      auto buffer = items_queries.request();
      size_t tmp;
      get_input_array_shapes(buffer, &num_queries, &tmp);
      if (tmp != dimension_) throw std::runtime_error("mismatch of queries dimension");
    }

    // search to find the queries
    std::vector<uint> neighbors_vec(num_queries * k_, 0);
    std::vector<float> distances_vec(num_queries * k_, HUGE_VAL_F32);
    {
      // initialize the batch
      std::vector<float*> batch_query_pointer(num_queries);
      std::vector<std::vector<std::pair<float, uint>>> batch_query_neighbors(num_queries);
      for (uint q = 0; q < num_queries; q++) {
        batch_query_pointer[q] = (float*)items_queries.data(q);
      }

      // perform the search
      {
        // perform the search over the batch
        py::gil_scoped_release l;
        alg_->search(batch_query_pointer, batch_query_neighbors);
      }

      // transfer result for output
      for (uint q = 0; q < num_queries; q++) {
        auto& q_neighbors = batch_query_neighbors[q];
        for (uint m = 0; m < q_neighbors.size(); m++) {
          neighbors_vec[q * k_ + m] = q_neighbors[m].second;
          distances_vec[q * k_ + m] = q_neighbors[m].first;
        }
      }
    }

    // Create numpy arrays referencing the std::vector memory (no need for custom deleters)
    return py::make_tuple(
        py::array_t<uint>(
            std::vector<py::ssize_t>{static_cast<py::ssize_t>(num_queries), static_cast<py::ssize_t>(k_)},  // shape
            std::vector<py::ssize_t>{static_cast<py::ssize_t>(k_ * sizeof(uint)),
                                     static_cast<py::ssize_t>(sizeof(uint))},  // strides
            neighbors_vec.data()),
        py::array_t<float>(
            std::vector<py::ssize_t>{static_cast<py::ssize_t>(num_queries), static_cast<py::ssize_t>(k_)},  // shape
            std::vector<py::ssize_t>{static_cast<py::ssize_t>(k_ * sizeof(float)),
                                     static_cast<py::ssize_t>(sizeof(float))},  // strides
            distances_vec.data()));
  }
};

PYBIND11_MODULE(swarm, m) {
  m.doc() = "Python bindings for CPU implementation of swarm";

  py::class_<SwarmCPUImplementation>(m, "SwarmCPU")
      .def(py::init<size_t, size_t, size_t, std::string>(), py::arg("dataset_size"), py::arg("dimension"),
           py::arg("max_degree"), py::arg("space") = "l2")
      .def("add_items", &SwarmCPUImplementation::add_items, py::arg("data"))
      .def("add_neighbors", &SwarmCPUImplementation::add_neighbors, py::arg("ids"), py::arg("neighbors"))
      .def("load_graph", &SwarmCPUImplementation::load_graph, py::arg("path"))
      .def("set_params", &SwarmCPUImplementation::set_params, py::arg("k"), py::arg("b"), py::arg("max_iterations")=10000)
      .def("search", &SwarmCPUImplementation::search, py::arg("queries"));
}