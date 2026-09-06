#pragma once
/**
 *@file graph.hpp
 *@author Cole Foster (cole_foster@brown.edu)
 *@brief Loading graphs for use in similarity search
 *@date 2025-12-01
 *
 *@copyright Copyright (c) 2025
 *
 */
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <typeinfo>
#include <utility>
#include <vector>

#include <omp.h>

#include <swarm/common.hpp>

namespace graphs {

using uint = uint32_t;
const uint INVALID_INDEX = std::numeric_limits<uint>::max();
inline bool file_exists(std::string filename) {
  struct stat buffer;
  return (stat(filename.c_str(), &buffer) == 0);
}

enum struct GraphName { NONE, HNSW, VAMANA, NSG, CAGRA };
inline std::string to_string(GraphName val) {
  switch (val) {
    case GraphName::HNSW:
      return "HNSW";
    case GraphName::VAMANA:
      return "VAMANA";
    case GraphName::NSG:
      return "NSG";
    case GraphName::CAGRA:
      return "CAGRA";
    default:
      return "NONE";
  }
}
inline GraphName to_GraphName(const std::string& str) {
  if (str.empty() || str == "NONE" || str == "FIXED") {
    return GraphName::NONE;
  } else if (str == "HNSW") {
    return GraphName::HNSW;
  } else if (str == "VAMANA") {
    printf("VAMANA detected..\n");
    return GraphName::VAMANA;
  } else if (str == "NSG") {
    return GraphName::NSG;
  } else if (str == "CAGRA") {
    return GraphName::CAGRA;
  } else {
    throw std::invalid_argument("Unknown graph type: " + str);
  }
}

struct GraphLoadOptions {
  size_t num_threads{0};
  size_t block_bytes{4U << 20};
  bool pin_threads{true};
};

namespace detail {

inline size_t checked_multiply(size_t first, size_t second,
                               const std::string& description) {
  if (first != 0 && second > std::numeric_limits<size_t>::max() / first) {
    throw std::overflow_error("Overflow computing " + description);
  }
  return first * second;
}

inline size_t checked_add(size_t first, size_t second,
                          const std::string& description) {
  if (second > std::numeric_limits<size_t>::max() - first) {
    throw std::overflow_error("Overflow computing " + description);
  }
  return first + second;
}

class FileDescriptor {
 public:
  explicit FileDescriptor(const std::string& path)
      : path_(path), fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
    if (fd_ < 0) {
      throw std::runtime_error("Unable to open '" + path_ + "': " +
                               std::strerror(errno));
    }
  }

  ~FileDescriptor() {
    if (fd_ >= 0) ::close(fd_);
  }

  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;

  int get() const { return fd_; }

  size_t size() const {
    struct stat status {};
    if (::fstat(fd_, &status) != 0) {
      throw std::runtime_error("Unable to stat '" + path_ + "': " +
                               std::strerror(errno));
    }
    if (status.st_size < 0) {
      throw std::runtime_error("Negative file size for: " + path_);
    }
    return static_cast<size_t>(status.st_size);
  }

 private:
  std::string path_;
  int fd_{-1};
};

inline void pread_exact(int fd, void* output, size_t bytes, size_t offset,
                        const std::string& path) {
  char* destination = static_cast<char*>(output);
  size_t completed = 0;
  while (completed < bytes) {
    const size_t remaining = bytes - completed;
    const size_t request = std::min(
        remaining, static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
    const ssize_t count =
        ::pread(fd, destination + completed, request,
                static_cast<off_t>(offset + completed));
    if (count < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("Failed reading '" + path + "': " +
                               std::strerror(errno));
    }
    if (count == 0) {
      throw std::runtime_error("Unexpected end of file while reading: " + path);
    }
    completed += static_cast<size_t>(count);
  }
}

inline void pin_current_thread(size_t cpu_id) {
  if (cpu_id >= CPU_SETSIZE) {
    throw std::runtime_error("CPU ID exceeds CPU_SETSIZE: " +
                             std::to_string(cpu_id));
  }
  cpu_set_t cpu_set;
  CPU_ZERO(&cpu_set);
  CPU_SET(cpu_id, &cpu_set);
  const int error =
      ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set), &cpu_set);
  if (error != 0) {
    throw std::runtime_error("Unable to pin graph loader thread " +
                             std::to_string(cpu_id) + " to CPU " +
                             std::to_string(cpu_id) + ": " +
                             std::strerror(error));
  }
}

inline size_t automatic_loader_threads() {
  const int processors = omp_get_num_procs();
  if (processors <= 0) return 1;
  return std::min<size_t>(
      {static_cast<size_t>(processors),
       static_cast<size_t>(swarm::MAX_CORES),
       static_cast<size_t>(CPU_SETSIZE)});
}

template <typename Function>
inline void parallel_blocks(size_t block_count,
                            const GraphLoadOptions& options,
                            const std::string& operation,
                            Function&& function) {
  if (block_count == 0) return;
  if (options.block_bytes == 0) {
    throw std::invalid_argument("Graph block_bytes must be greater than zero");
  }
  const size_t requested_threads =
      options.num_threads == 0 ? automatic_loader_threads()
                               : options.num_threads;
  if (requested_threads == 0 || requested_threads > swarm::MAX_CORES ||
      requested_threads > CPU_SETSIZE ||
      requested_threads >
          static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Invalid graph loader thread count: " +
                                std::to_string(requested_threads));
  }
  const size_t active_threads = std::min(requested_threads, block_count);

  std::atomic<bool> failed{false};
  std::mutex error_mutex;
  std::string worker_error;
  auto record_error = [&](const std::string& message) {
    bool expected = false;
    if (failed.compare_exchange_strong(expected, true)) {
      std::lock_guard<std::mutex> guard(error_mutex);
      worker_error = message;
    }
  };

  const int previous_dynamic = omp_get_dynamic();
  omp_set_dynamic(0);
#pragma omp parallel num_threads(static_cast<int>(active_threads)) shared(failed, worker_error)
  {
    const size_t thread_id = static_cast<size_t>(omp_get_thread_num());
    try {
      if (options.pin_threads) pin_current_thread(thread_id);
    } catch (const std::exception& error) {
      record_error(error.what());
    }

#pragma omp for schedule(static, 1)
    for (size_t block = 0; block < block_count; ++block) {
      if (failed.load(std::memory_order_relaxed)) continue;
      try {
        function(block);
      } catch (const std::exception& error) {
        record_error(error.what());
      }
    }
  }
  omp_set_dynamic(previous_dynamic);

  if (failed.load()) {
    throw std::runtime_error("Unable to " + operation + ": " + worker_error);
  }
}

inline std::unique_ptr<uint[]> allocate_first_touched(
    size_t elements, uint value, const GraphLoadOptions& options,
    const std::string& description) {
  const size_t bytes =
      checked_multiply(elements, sizeof(uint), description + " byte count");
  std::unique_ptr<uint[]> output;
  try {
    output.reset(new uint[elements]);
  } catch (const std::bad_alloc&) {
    throw std::runtime_error("Unable to allocate " + std::to_string(bytes) +
                             " bytes for " + description);
  }

  const size_t elements_per_block =
      std::max<size_t>(1, options.block_bytes / sizeof(uint));
  const size_t block_count =
      elements / elements_per_block +
      static_cast<size_t>(elements % elements_per_block != 0);
  parallel_blocks(block_count, options, "first-touch " + description,
                  [&](size_t block) {
                    const size_t begin = block * elements_per_block;
                    const size_t end =
                        std::min(elements, begin + elements_per_block);
                    std::fill(output.get() + begin, output.get() + end, value);
                  });
  return output;
}

}  // namespace detail

/* initialiations for I/O funcs */
void load_graph_fixed_degree(const std::string& path, uint*& graph,
                             size_t& num_rows, size_t& num_cols,
                             const GraphLoadOptions& options = {});
void save_graph_fixed_degree(std::string path, uint*& graph, size_t num_rows, size_t num_cols);
void load_graph_hnsw(const std::string& path, uint*& graph, size_t& num_rows,
                     size_t& num_cols,
                     const GraphLoadOptions& options = {});
void load_graph_parlayann(const std::string& path, uint*& graph,
                          size_t& num_rows, size_t& num_cols,
                          const GraphLoadOptions& options = {});
void load_array(std::string path, std::vector<uint>& array, size_t& num_elements);
void save_array(std::string path, std::vector<uint>& array, size_t& num_elements);

// MARK: GRAPH
class Graph {
 private:
  /* graph */
  GraphName graph_name_{GraphName::NONE};
  uint* graph_{nullptr};
  size_t dataset_size_{0};
  size_t max_degree_{0};
  size_t graph_stride_{0};

 public:
  Graph() = default;
  Graph(size_t dataset_size, size_t max_degree,
        const GraphLoadOptions& options = {}) {
    init(dataset_size, max_degree, options);
  }
  ~Graph() { clear(); }
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  Graph(Graph&& other) noexcept { *this = std::move(other); }
  Graph& operator=(Graph&& other) noexcept {
    if (this == &other) return *this;
    clear();
    graph_name_ = other.graph_name_;
    graph_ = std::exchange(other.graph_, nullptr);
    dataset_size_ = std::exchange(other.dataset_size_, 0);
    max_degree_ = std::exchange(other.max_degree_, 0);
    graph_stride_ = std::exchange(other.graph_stride_, 0);
    other.graph_name_ = GraphName::NONE;
    return *this;
  }

  /* initialize a graph in memory */
  inline void init(size_t dataset_size, size_t max_degree,
                   const GraphLoadOptions& options = {}) {
    if (dataset_size == 0) {
      throw std::invalid_argument("Graph dataset size must be greater than zero");
    }
    clear();
    dataset_size_ = dataset_size;
    max_degree_ = max_degree;
    graph_stride_ = detail::checked_add(max_degree_, 1, "graph stride");
    const size_t elements = detail::checked_multiply(
        dataset_size_, graph_stride_, "graph element count");
    graph_ = detail::allocate_first_touched(
                 elements, INVALID_INDEX, options, "graph")
                 .release();
  }


  inline void clear() {
    if (graph_) delete[] graph_;
    graph_ = nullptr;
    graph_name_ = GraphName::NONE;
    dataset_size_ = 0;
    max_degree_ = 0;
    graph_stride_ = 0;
  }

  inline void print_info() const {
    printf("Graph Information\n");
    printf(" * graph: %s\n", to_string(graph_name_).c_str());
    printf(" * dataset_size: %lu\n", dataset_size_);
    printf(" * max_degree: %lu\n", max_degree_);
  }

  /* setters */
  inline void set_neighbors(uint index, const std::vector<uint>& neighbors) {
    if (index >= dataset_size_) throw std::runtime_error("error: index exceeded dataset size");
    uint num_neighbors = (uint) neighbors.size();
    if (num_neighbors > max_degree_) num_neighbors = max_degree_;
    graph_[index * graph_stride_] = num_neighbors;
    memcpy((graph_ + index * graph_stride_ + 1), neighbors.data(), num_neighbors * sizeof(uint));
    return;
  }

  /* getters */
  inline size_t get_dataset_size() const { return dataset_size_; }
  inline size_t get_max_degree() const { return max_degree_; }
  inline const uint* get_graph() const { return graph_; }
  inline const uint* get_neighbors(uint index, uint& num_neighbors) const {
    num_neighbors = *(graph_ + index * graph_stride_);
    return graph_ + index * graph_stride_ + 1;
  }
  inline uint get_num_neighbors(uint index) const {
    uint num_neighbors = *(graph_ + index * graph_stride_);
    return num_neighbors;
  }
  inline std::vector<uint> get_neighbors(uint index) const {
    if (!graph_) throw std::runtime_error("No graph defined!\n");
    if (index >= dataset_size_) throw std::runtime_error("Element is out of bounds!\n");
    /* copy the neighbors over */
    uint num_neighbors;
    const uint* neighbors_ptr = get_neighbors(index, num_neighbors);
    std::vector<uint> neighbors(num_neighbors);
    memcpy(neighbors.data(), neighbors_ptr, num_neighbors * sizeof(uint));
    return neighbors;
  }

  /* load graph from file, based on the type of file */
  inline void load(const std::string& path,
                   GraphName graph_name = GraphName::NONE,
                   const GraphLoadOptions& options = {}) {
    clear();
    graph_name_ = graph_name;
    printf("Loading graph type: %s\n", to_string(graph_name_).c_str());
    if (graph_name_ == GraphName::NONE) {
      load_graph_fixed_degree(path, graph_, dataset_size_, graph_stride_,
                              options);
      max_degree_ = graph_stride_ - 1;
    } else if (graph_name_ == GraphName::HNSW) {
      load_graph_hnsw(path, graph_, dataset_size_, graph_stride_, options);
      max_degree_ = graph_stride_ - 1;
    } else if (graph_name_ == GraphName::VAMANA) {
      load_graph_parlayann(path, graph_, dataset_size_, graph_stride_,
                           options);
      max_degree_ = graph_stride_ - 1;
    } else {
      throw std::runtime_error("Unknown graph_name specified: " + to_string(graph_name_));
    }
  };

  /* save graph to file, using fixed-degree saving */
  inline void save(std::string path) {
    printf("Saving graph to: %s\n", path.c_str());
    save_graph_fixed_degree(path, graph_, dataset_size_, graph_stride_);
  }
};

// MARK: DEFINITIONS

void load_graph_fixed_degree(const std::string& path, uint*& graph,
                             size_t& num_rows, size_t& num_cols,
                             const GraphLoadOptions& options) {
  detail::FileDescriptor input(path);
  uint32_t header[2]{};
  detail::pread_exact(input.get(), header, sizeof(header), 0, path);
  if (header[0] == 0 || header[1] == 0) {
    throw std::runtime_error("Graph has zero rows or columns: " + path);
  }

  num_rows = static_cast<size_t>(header[0]);
  num_cols = static_cast<size_t>(header[1]);
  const size_t elements =
      detail::checked_multiply(num_rows, num_cols, "graph element count");
  const size_t payload_bytes = detail::checked_multiply(
      elements, sizeof(uint), "graph payload byte count");
  const size_t expected_file_size = detail::checked_add(
      sizeof(header), payload_bytes, "graph file size");
  if (input.size() != expected_file_size) {
    throw std::runtime_error(
        "Graph file size mismatch for '" + path + "': got " +
        std::to_string(input.size()) + ", expected " +
        std::to_string(expected_file_size));
  }

  std::unique_ptr<uint[]> output;
  try {
    output.reset(new uint[elements]);
  } catch (const std::bad_alloc&) {
    throw std::runtime_error("Unable to allocate " +
                             std::to_string(payload_bytes) +
                             " bytes for graph: " + path);
  }

  const size_t elements_per_block =
      std::max<size_t>(1, options.block_bytes / sizeof(uint));
  const size_t block_count =
      elements / elements_per_block +
      static_cast<size_t>(elements % elements_per_block != 0);
  detail::parallel_blocks(block_count, options, "load graph '" + path + "'",
                          [&](size_t block) {
                            const size_t first = block * elements_per_block;
                            const size_t count =
                                std::min(elements_per_block, elements - first);
                            const size_t byte_offset = detail::checked_add(
                                sizeof(header),
                                detail::checked_multiply(
                                    first, sizeof(uint), "graph read offset"),
                                "graph read offset");
                            detail::pread_exact(
                                input.get(), output.get() + first,
                                count * sizeof(uint), byte_offset, path);
                          });
  graph = output.release();
}

/* save a graph to file, fixed-degree array */
void save_graph_fixed_degree(std::string path, uint*& graph, size_t num_rows, size_t num_cols) {
  // Open the file for writing
  std::ofstream output_file(path, std::ios::binary);
  if (!output_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Write the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t nr = (uint32_t)num_rows;
  output_file.write(reinterpret_cast<char*>(&nr), sizeof(uint32_t));

  // Write the num cols (first 4 bytes, i.e., an uint32_t)
  uint32_t nc = (uint32_t)num_cols;
  output_file.write(reinterpret_cast<char*>(&nc), sizeof(uint32_t));

  // Write all the vectors to file
  output_file.write(reinterpret_cast<char*>(graph), num_rows * num_cols * sizeof(uint));

  // Close the file
  output_file.close();
  return;
}

/* load the hnsw graph from file */
void load_graph_hnsw(const std::string& path, uint*& graph, size_t& num_rows,
                     size_t& num_cols, const GraphLoadOptions& options) {
  // open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // read the values, as done for hnsw
  {
    auto read_value = [&](auto& value, const char* description) {
      input_file.read(reinterpret_cast<char*>(&value), sizeof(value));
      if (!input_file) {
        throw std::runtime_error("Unable to read HNSW " +
                                 std::string(description) + " from: " + path);
      }
    };

    size_t offsetLevel0_;
    read_value(offsetLevel0_, "level-0 offset");
    size_t max_elements_;
    read_value(max_elements_, "maximum element count");
    size_t cur_element_count;
    read_value(cur_element_count, "current element count");
    num_rows = cur_element_count;  // number of elements
    size_t size_data_per_element_;
    read_value(size_data_per_element_, "row size");
    size_t label_offset_;
    read_value(label_offset_, "label offset");
    size_t offsetData_;
    read_value(offsetData_, "data offset");
    int maxlevel_;
    read_value(maxlevel_, "maximum level");
    uint enterpoint_node_;
    read_value(enterpoint_node_, "entry point");
    size_t maxM_;
    read_value(maxM_, "maximum upper-layer degree");
    size_t maxM0_;  // 2*M_
    read_value(maxM0_, "maximum level-0 degree");
    num_cols = detail::checked_add(maxM0_, 1, "HNSW graph stride");
    size_t M_;
    read_value(M_, "upper-layer degree");
    double mult_;
    read_value(mult_, "level multiplier");
    size_t ef_construction_;
    read_value(ef_construction_, "construction beam width");

    if (num_rows == 0 || num_rows > max_elements_ || maxM0_ == 0 ||
        size_data_per_element_ == 0) {
      throw std::runtime_error("Invalid HNSW graph header: " + path);
    }

    /// size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(size_t);
    // size_links_level0_ = maxM0_ * sizeof(uint) + sizeof(uint);
    // data_size_ = s->get_data_size() which is dimension*sizeof(float), but dimension is unknown

    // the format of data_level0_memory_:
    // - each row of size: size_data_per_element_
    // - store the neighbors linkedlist first, of size size_links_level0_
    // - then store the data vector, of size data_size_
    // - then store the id, of size size_t
    const size_t size_links_level0_ = detail::checked_add(
        detail::checked_multiply(maxM0_, sizeof(uint),
                                 "HNSW link-list size"),
        sizeof(uint), "HNSW link-list size");
    if (size_data_per_element_ < size_links_level0_ + sizeof(size_t)) {
      throw std::runtime_error("HNSW row is smaller than its links and label: " +
                               path);
    }
    size_t bytes_remaining = size_data_per_element_ - size_links_level0_;
    size_t data_size_ = bytes_remaining - sizeof(size_t);

    const auto pos_start_data = input_file.tellg();  // to return to
    if (pos_start_data == std::streampos(-1)) {
      throw std::runtime_error("Unable to locate HNSW level-0 data: " + path);
    }
    const size_t level_zero_offset =
        static_cast<size_t>(static_cast<std::streamoff>(pos_start_data));
    const size_t required_file_size = detail::checked_add(
        level_zero_offset,
        detail::checked_multiply(num_rows, size_data_per_element_,
                                 "HNSW level-0 byte count"),
        "HNSW minimum file size");
    detail::FileDescriptor size_check(path);
    if (size_check.size() < required_file_size) {
      throw std::runtime_error("HNSW level-0 data is truncated: " + path);
    }

    const size_t graph_elements = detail::checked_multiply(
        num_rows, num_cols, "HNSW graph element count");
    std::unique_ptr<uint[]> output = detail::allocate_first_touched(
        graph_elements, 0, options, "HNSW graph");

    // start by reading the labels for each point
    std::vector<size_t> label_vec(num_rows);
    for (size_t i = 0; i < num_rows; i++) {  // this is internal id
      input_file.seekg(size_links_level0_ + data_size_,
                       input_file.cur);  // skip neighbors and label

      // read the external label, add to the map
      size_t label;
      read_value(label, "external label");
      if (label >= num_rows) {
        throw std::runtime_error("HNSW external label is out of range: " +
                                 std::to_string(label));
      }
      label_vec[i] = label;
    }

    // now read the links, converting internal ids to their external labels
    input_file.clear();
    input_file.seekg(pos_start_data, input_file.beg);

    const size_t chunk_rows =
        std::max<size_t>(1, options.block_bytes / size_data_per_element_);
    std::vector<char> chunk_buffer(detail::checked_multiply(
        std::min(chunk_rows, num_rows), size_data_per_element_,
        "HNSW input buffer size"));

    for (size_t chunk_start = 0; chunk_start < num_rows; chunk_start += chunk_rows) {
      size_t rows_this_chunk = std::min(chunk_rows, num_rows - chunk_start);
      size_t bytes_this_chunk = rows_this_chunk * size_data_per_element_;

      // Read 100k full rows at a time:
      // [links | vector data | label] for each row.
      input_file.read(reinterpret_cast<char*>(chunk_buffer.data()), bytes_this_chunk);
      if (!input_file) {
        throw std::runtime_error("Failed while reading HNSW level-0 chunk");
      }

      for (size_t local_i = 0; local_i < rows_this_chunk; local_i++) {
        size_t i = chunk_start + local_i;  // internal id
        size_t external_i = label_vec[i];

        const char* row_ptr = chunk_buffer.data() + local_i * size_data_per_element_;

        // The linked list is at the start of each row.
        const uint* tmp_vec = reinterpret_cast<const uint*>(row_ptr);

        // convert to the proper labels
        uint num_neighbors = tmp_vec[0];
        if (num_neighbors > maxM0_) {
          throw std::runtime_error("HNSW node degree exceeds maximum degree");
        }
        output[external_i * num_cols] = num_neighbors;

        for (uint j = 0; j < num_neighbors; j++) {
          uint internal_neighbor = tmp_vec[j + 1];
          if (internal_neighbor >= num_rows) {
            throw std::runtime_error("HNSW neighbor ID is out of range");
          }
          output[external_i * num_cols + j + 1] =
              static_cast<uint>(label_vec[internal_neighbor]);
        }
      }
    }

    // no need to read the links from the upper layer
    graph = output.release();
  }

  input_file.close();
  return;
};  // fn load_graph_hnsw




/* load a graph created by parlayann from file */
void load_graph_parlayann(const std::string& path, uint*& graph,
                          size_t& num_rows, size_t& num_cols,
                          const GraphLoadOptions& options) {
  // Open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t nr;
  input_file.read(reinterpret_cast<char*>(&nr), sizeof(uint32_t));
  if (!input_file || nr == 0) {
    throw std::runtime_error("Invalid Vamana graph row count: " + path);
  }
  num_rows = static_cast<size_t>(nr);

  // Read the max degree (parlayann does this)
  uint32_t max_degree;
  input_file.read(reinterpret_cast<char*>(&max_degree), sizeof(uint32_t));
  if (!input_file) {
    throw std::runtime_error("Unable to read Vamana maximum degree: " + path);
  }
  num_cols = detail::checked_add(static_cast<size_t>(max_degree), 1,
                                 "Vamana graph stride");

  const size_t graph_elements = detail::checked_multiply(
      num_rows, num_cols, "Vamana graph element count");

  /* read the degree for each node (parlayann style) */
  std::vector<uint32_t> vec_degree(num_rows);
  const size_t degree_bytes = detail::checked_multiply(
      num_rows, sizeof(uint32_t), "Vamana degree byte count");
  input_file.read(reinterpret_cast<char*>(vec_degree.data()), degree_bytes);
  if (!input_file) {
    throw std::runtime_error("Unable to read Vamana degree array: " + path);
  }

  size_t neighbor_count = 0;
  for (const uint32_t degree : vec_degree) {
    if (degree > max_degree) {
      throw std::runtime_error("Vamana node degree exceeds maximum degree");
    }
    neighbor_count = detail::checked_add(
        neighbor_count, static_cast<size_t>(degree),
        "Vamana neighbor count");
  }
  const size_t expected_file_size = detail::checked_add(
      2 * sizeof(uint32_t),
      detail::checked_add(
          degree_bytes,
          detail::checked_multiply(neighbor_count, sizeof(uint32_t),
                                   "Vamana neighbor byte count"),
          "Vamana payload byte count"),
      "Vamana file size");
  detail::FileDescriptor size_check(path);
  const size_t actual_file_size = size_check.size();
  if (actual_file_size != expected_file_size) {
    throw std::runtime_error(
        "Vamana graph file size mismatch for '" + path + "': got " +
        std::to_string(actual_file_size) + ", expected " +
        std::to_string(expected_file_size));
  }

  std::unique_ptr<uint[]> output = detail::allocate_first_touched(
      graph_elements, 0, options, "Vamana graph");

  /* read the neighbors (compressed format) */
  for (size_t i = 0; i < num_rows; i++) {
    uint32_t degree = vec_degree[i];
    output[i * num_cols] = degree;

    /* read the neighbors */
    uint32_t* ptr = output.get() + i * num_cols + 1;
    input_file.read(reinterpret_cast<char*>(ptr), degree * sizeof(uint32_t));
    if (!input_file) {
      throw std::runtime_error("Unable to read Vamana neighbors: " + path);
    }
    for (uint32_t neighbor = 0; neighbor < degree; ++neighbor) {
      if (ptr[neighbor] >= num_rows) {
        throw std::runtime_error("Vamana neighbor ID is out of range");
      }
    }
  }

  input_file.close();
  graph = output.release();
};  // fn load_graph_parlayann

/* load an array of uint */
void load_array(std::string path, std::vector<uint>& array) {
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t num_elements;
  input_file.read(reinterpret_cast<char*>(&num_elements), sizeof(uint32_t));

  // Write all the vectors to file
  array.resize(num_elements);
  input_file.read(reinterpret_cast<char*>(array.data()), num_elements * sizeof(uint));
  input_file.close();
  return;
}



/* save an array of uint */
void save_array(std::string path, const std::vector<uint>& array) {
  std::ofstream output_file(path, std::ios::binary);
  if (!output_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Write the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t num_elements = (uint32_t) array.size();
  output_file.write(reinterpret_cast<char*>(&num_elements), sizeof(uint32_t));

  // Write all the vectors to file
  output_file.write(reinterpret_cast<const char*>(array.data()), num_elements * sizeof(uint));
  output_file.close();
  return;
}




};  // namespace graphs
