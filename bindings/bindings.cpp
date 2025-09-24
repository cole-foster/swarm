#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <omp.h>
#include <fstream>
#include <sys/stat.h>

namespace py = pybind11;

// MARK: HELPERS
inline void get_input_array_shapes(const py::buffer_info& buffer, size_t* rows, size_t* features) {
    if (buffer.ndim != 2 && buffer.ndim != 1) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Input vector data wrong shape. Number of dimensions %d. Data must be a 1D or 2D array.", buffer.ndim);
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
inline bool fileExists(std::string filename) {
    struct stat buffer;
    return (stat(filename.c_str(), &buffer) == 0);
}

///@brief Load the graph from file
///
///@param graph_path 
///@param graph 
///
void load_graph(std::string graph_path, std::vector<std::vector<uint>>& graph) {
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
      in.read((char*)graph[i].data(), num_neighbors*sizeof(uint));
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
  size_t num_processes_ = 1;
  size_t beam_size_ = 1;
  size_t max_iterations = 10000;

  // constructor!
  SwarmCPUImplementation(size_t dataset_size, size_t dimension, size_t max_degree, std::string space_name = "l2"):
   dataset_size_(dataset_size), dimension_(dimension), max_degree_(max_degree) {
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

  ///@brief Load the graph from file to the index 
  ///
  ///@param path 
  ///
  void load_graph(std::string path) {
    std::vector<std::vector<uint>> graph;
    if (fileExists(graph_path)) {
        load_graph(graph_path, graph);
    } else {
        printf(" * graph file not found: %s\n", graph_path.c_str());
        throw std::runtime_error("graph file not found");
    }
    alg_->load_graph(graph);
    alg_->print_graph_stats();
  }
};



PYBIND11_MODULE(swarm, m) {
  m.doc() = "Python bindings for CPU implementation of swarm";

  py::class_<SwarmCPUImplementation>(m, "SwarmCPU")
    .def(py::init<size_t, size_t, size_t, std::string>(), py::arg("dataset_size"), py::arg("dimension"), py::arg("max_degree"), 
             py::arg("space") = "l2")
    .def("add_items", &SwarmCPUImplementation::add_items, py::arg("data"))
    .def("load_graph", &SwarmCPUImplementation::load_graph, py::arg("path"));
}