#pragma once
/**
 *@file datasets.hpp
 *@author Cole Foster (cole_foster@brown.edu)
 *@brief Path-independent matrix and ground-truth loading
 *@date 2025-11-26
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
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <omp.h>

#include <swarm/common.hpp>

namespace datasets {

// The source type on disk. Matrix storage is always tightly packed float.
enum struct DataType { Float, Int8, UInt8 };

inline std::string to_string(DataType value) {
  switch (value) {
    case DataType::Float:
      return "float";
    case DataType::Int8:
      return "int8";
    case DataType::UInt8:
      return "uint8";
  }
  throw std::invalid_argument("Unknown datasets::DataType value");
}

inline DataType to_data_type(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (value == "float" || value == "float32") return DataType::Float;
  if (value == "int8" || value == "int8_t") return DataType::Int8;
  if (value == "uint8" || value == "uint8_t") return DataType::UInt8;
  throw std::invalid_argument("Unknown data type '" + value +
                              "'; expected float, int8, or uint8");
}

struct MatrixLoadOptions {
  size_t maximum_rows{0};
  size_t num_threads{0};
  size_t block_bytes{4U << 20};
  bool pin_threads{true};
};

namespace detail {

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
    if (!S_ISREG(status.st_mode)) {
      throw std::runtime_error("Input is not a regular file: " + path_);
    }
    if (status.st_size < 0 ||
        static_cast<uintmax_t>(status.st_size) >
            static_cast<uintmax_t>(std::numeric_limits<size_t>::max())) {
      throw std::runtime_error("File is too large to address: " + path_);
    }
    return static_cast<size_t>(status.st_size);
  }

 private:
  std::string path_;
  int fd_{-1};
};

inline size_t checked_multiply(size_t left, size_t right,
                               const std::string& description) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
    throw std::runtime_error("Size overflow while computing " + description);
  }
  return left * right;
}

inline size_t checked_add(size_t left, size_t right,
                          const std::string& description) {
  if (right > std::numeric_limits<size_t>::max() - left) {
    throw std::runtime_error("Size overflow while computing " + description);
  }
  return left + right;
}

inline void pread_exact(int fd, void* destination, size_t bytes,
                        size_t offset, const std::string& path) {
  const size_t maximum_offset =
      static_cast<size_t>(std::numeric_limits<off_t>::max());
  if (offset > maximum_offset || bytes > maximum_offset - offset) {
    throw std::runtime_error("Read offset is too large for: " + path);
  }

  auto* output = static_cast<unsigned char*>(destination);
  size_t completed = 0;
  while (completed < bytes) {
    const size_t request =
        std::min(bytes - completed,
                 static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
    const ssize_t count =
        ::pread(fd, output + completed, request,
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

inline size_t source_element_size(DataType type) {
  switch (type) {
    case DataType::Float:
      return sizeof(float);
    case DataType::Int8:
      return sizeof(int8_t);
    case DataType::UInt8:
      return sizeof(uint8_t);
  }
  throw std::invalid_argument("Unknown datasets::DataType value");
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
    throw std::runtime_error("Unable to pin loader thread " +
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

struct MatrixHeader {
  uint32_t rows;
  uint32_t dimensions;
};
static_assert(sizeof(MatrixHeader) == 2 * sizeof(uint32_t));

inline MatrixHeader read_matrix_header(int fd, const std::string& path) {
  MatrixHeader header{};
  pread_exact(fd, &header, sizeof(header), 0, path);
  if (header.rows == 0 || header.dimensions == 0) {
    throw std::runtime_error("Matrix has zero rows or dimensions: " + path);
  }
  return header;
}

}  // namespace detail

class Matrix {
 public:
  Matrix() = default;
  ~Matrix() = default;
  Matrix(Matrix&&) noexcept = default;
  Matrix& operator=(Matrix&&) noexcept = default;
  Matrix(const Matrix&) = delete;
  Matrix& operator=(const Matrix&) = delete;

  static Matrix load(const std::string& path, DataType source_type,
                     const MatrixLoadOptions& options = {}) {
    if (options.block_bytes == 0) {
      throw std::invalid_argument("Matrix block_bytes must be greater than zero");
    }

    detail::FileDescriptor input(path);
    const detail::MatrixHeader header =
        detail::read_matrix_header(input.get(), path);
    const size_t source_size = detail::source_element_size(source_type);
    const size_t full_elements = detail::checked_multiply(
        static_cast<size_t>(header.rows),
        static_cast<size_t>(header.dimensions), "matrix element count");
    const size_t full_payload = detail::checked_multiply(
        full_elements, source_size, "matrix payload size");
    const size_t expected_file_size = detail::checked_add(
        sizeof(detail::MatrixHeader), full_payload, "matrix file size");
    const size_t actual_file_size = input.size();
    if (actual_file_size != expected_file_size) {
      throw std::runtime_error(
          "Matrix file size mismatch for '" + path + "': got " +
          std::to_string(actual_file_size) + ", expected " +
          std::to_string(expected_file_size) + " for " +
          to_string(source_type) + " data");
    }

    Matrix matrix;
    matrix.rows_ =
        options.maximum_rows == 0
            ? static_cast<size_t>(header.rows)
            : std::min(options.maximum_rows, static_cast<size_t>(header.rows));
    matrix.dimension_ = static_cast<size_t>(header.dimensions);
    const size_t output_elements = detail::checked_multiply(
        matrix.rows_, matrix.dimension_, "loaded matrix element count");
    const size_t output_bytes = detail::checked_multiply(
        output_elements, sizeof(float), "loaded matrix byte count");

    try {
      // Value initialization would first-touch the output on this thread.
      matrix.values_.reset(new float[output_elements]);
    } catch (const std::bad_alloc&) {
      throw std::runtime_error("Unable to allocate " +
                               std::to_string(output_bytes) +
                               " bytes for matrix: " + path);
    }

    const size_t source_row_bytes = detail::checked_multiply(
        matrix.dimension_, source_size, "source row size");
    const size_t rows_per_chunk =
        std::max<size_t>(1, options.block_bytes / source_row_bytes);
    const size_t num_chunks =
        matrix.rows_ / rows_per_chunk +
        static_cast<size_t>(matrix.rows_ % rows_per_chunk != 0);

    const size_t requested_threads =
        options.num_threads == 0 ? detail::automatic_loader_threads()
                                 : options.num_threads;
    if (requested_threads == 0 || requested_threads > swarm::MAX_CORES ||
        requested_threads > CPU_SETSIZE ||
        requested_threads >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("Invalid matrix loader thread count: " +
                                  std::to_string(requested_threads));
    }
    const size_t active_threads = std::min(requested_threads, num_chunks);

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
#pragma omp parallel num_threads(static_cast<int>(active_threads)) shared(matrix, failed, worker_error)
    {
      const size_t thread_id = static_cast<size_t>(omp_get_thread_num());
      try {
        if (options.pin_threads) detail::pin_current_thread(thread_id);
      } catch (const std::exception& error) {
        record_error(error.what());
      }

      std::vector<int8_t> signed_buffer;
      std::vector<uint8_t> unsigned_buffer;
      try {
        const size_t maximum_chunk_rows =
            std::min(rows_per_chunk, matrix.rows_);
        const size_t maximum_chunk_elements = detail::checked_multiply(
            maximum_chunk_rows, matrix.dimension_,
            "matrix conversion buffer element count");
        if (source_type == DataType::Int8) {
          signed_buffer.resize(maximum_chunk_elements);
        } else if (source_type == DataType::UInt8) {
          unsigned_buffer.resize(maximum_chunk_elements);
        }
      } catch (const std::exception& error) {
        record_error(error.what());
      }

#pragma omp for schedule(static, 1)
      for (size_t chunk = 0; chunk < num_chunks; ++chunk) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
          const size_t first_row = chunk * rows_per_chunk;
          const size_t chunk_rows =
              std::min(rows_per_chunk, matrix.rows_ - first_row);
          const size_t chunk_elements = detail::checked_multiply(
              chunk_rows, matrix.dimension_, "matrix chunk element count");
          const size_t chunk_bytes = detail::checked_multiply(
              chunk_elements, source_size, "matrix chunk byte count");
          const size_t row_offset = detail::checked_multiply(
              first_row, source_row_bytes, "matrix chunk file offset");
          const size_t file_offset = detail::checked_add(
              sizeof(detail::MatrixHeader), row_offset,
              "matrix chunk file offset");
          float* output =
              matrix.values_.get() + first_row * matrix.dimension_;

          if (source_type == DataType::Float) {
            detail::pread_exact(input.get(), output, chunk_bytes, file_offset,
                                path);
          } else if (source_type == DataType::Int8) {
            detail::pread_exact(input.get(), signed_buffer.data(), chunk_bytes,
                                file_offset, path);
            for (size_t i = 0; i < chunk_elements; ++i) {
              output[i] = static_cast<float>(signed_buffer[i]);
            }
          } else {
            detail::pread_exact(input.get(), unsigned_buffer.data(),
                                chunk_bytes, file_offset, path);
            for (size_t i = 0; i < chunk_elements; ++i) {
              output[i] = static_cast<float>(unsigned_buffer[i]);
            }
          }
        } catch (const std::exception& error) {
          record_error(error.what());
        }
      }
    }
    omp_set_dynamic(previous_dynamic);

    if (failed.load()) {
      throw std::runtime_error("Unable to load matrix '" + path + "': " +
                               worker_error);
    }
    return matrix;
  }

  const float* data() const {
    if (!values_) throw std::runtime_error("Matrix has no data");
    return values_.get();
  }

  const float* row(size_t row_id) const {
    if (row_id >= rows_) {
      throw std::out_of_range("Matrix row is out of range: " +
                              std::to_string(row_id));
    }
    return values_.get() + row_id * dimension_;
  }

  size_t rows() const { return rows_; }
  size_t dimension() const { return dimension_; }
  size_t size_bytes() const { return rows_ * dimension_ * sizeof(float); }

  std::vector<const float*> row_pointers(size_t maximum_rows = 0) const {
    const size_t count =
        maximum_rows == 0 ? rows_ : std::min(maximum_rows, rows_);
    std::vector<const float*> pointers(count);
    for (size_t i = 0; i < count; ++i) pointers[i] = row(i);
    return pointers;
  }

 private:
  std::unique_ptr<float[]> values_;
  size_t rows_{0};
  size_t dimension_{0};
};

class GroundTruth {
 public:
  GroundTruth() = default;
  ~GroundTruth() = default;
  GroundTruth(GroundTruth&&) noexcept = default;
  GroundTruth& operator=(GroundTruth&&) noexcept = default;
  GroundTruth(const GroundTruth&) = delete;
  GroundTruth& operator=(const GroundTruth&) = delete;

  static GroundTruth load(const std::string& path) {
    detail::FileDescriptor input(path);
    const detail::MatrixHeader header =
        detail::read_matrix_header(input.get(), path);
    const size_t count = detail::checked_multiply(
        static_cast<size_t>(header.rows),
        static_cast<size_t>(header.dimensions),
        "ground-truth neighbor count");
    const size_t id_bytes = detail::checked_multiply(
        count, sizeof(uint32_t), "ground-truth ID size");
    const size_t distance_bytes = detail::checked_multiply(
        count, sizeof(float), "ground-truth distance size");
    const size_t expected_size = detail::checked_add(
        detail::checked_add(sizeof(detail::MatrixHeader), id_bytes,
                            "ground-truth file size"),
        distance_bytes, "ground-truth file size");
    const size_t actual_size = input.size();
    if (actual_size != expected_size) {
      throw std::runtime_error(
          "Ground-truth file size mismatch for '" + path + "': got " +
          std::to_string(actual_size) + ", expected " +
          std::to_string(expected_size));
    }

    GroundTruth ground_truth;
    ground_truth.rows_ = static_cast<size_t>(header.rows);
    ground_truth.neighbors_per_query_ =
        static_cast<size_t>(header.dimensions);
    ground_truth.neighbors_.resize(count);
    ground_truth.distances_.resize(count);
    detail::pread_exact(input.get(), ground_truth.neighbors_.data(), id_bytes,
                        sizeof(detail::MatrixHeader), path);
    detail::pread_exact(input.get(), ground_truth.distances_.data(),
                        distance_bytes,
                        sizeof(detail::MatrixHeader) + id_bytes, path);
    return ground_truth;
  }

  const uint32_t* row(size_t query_id) const {
    if (query_id >= rows_) {
      throw std::out_of_range("Ground-truth row is out of range: " +
                              std::to_string(query_id));
    }
    return neighbors_.data() + query_id * neighbors_per_query_;
  }

  const float* distance_row(size_t query_id) const {
    if (query_id >= rows_) {
      throw std::out_of_range("Ground-truth row is out of range: " +
                              std::to_string(query_id));
    }
    return distances_.data() + query_id * neighbors_per_query_;
  }

  size_t rows() const { return rows_; }
  size_t neighbors_per_query() const { return neighbors_per_query_; }

  template <typename Index>
  double compute_recall(
      const std::vector<std::vector<std::pair<float, Index>>>& results,
      size_t k) const {
    if (results.empty()) {
      throw std::invalid_argument("Cannot compute recall for zero queries");
    }
    if (results.size() > rows_) {
      throw std::invalid_argument(
          "Search results contain more queries than ground truth");
    }
    if (k == 0 || k > neighbors_per_query_) {
      throw std::invalid_argument(
          "Recall k must be between one and the ground-truth width");
    }

    size_t total_hits = 0;
    for (size_t query = 0; query < results.size(); ++query) {
      const uint32_t* expected = row(query);
      const float kth_distance = distance_row(query)[k - 1];
      std::unordered_set<uint32_t> seen;
      const size_t result_count = std::min(k, results[query].size());
      for (size_t i = 0; i < result_count; ++i) {
        const uintmax_t value =
            static_cast<uintmax_t>(results[query][i].second);
        if (value > std::numeric_limits<uint32_t>::max()) continue;

        const uint32_t candidate = static_cast<uint32_t>(value);
        if (!seen.insert(candidate).second) continue;
        if (std::find(expected, expected + k, candidate) != expected + k ||
            results[query][i].first <= kth_distance) {
          ++total_hits;
        }
      }
    }
    return static_cast<double>(total_hits) /
           static_cast<double>(results.size() * k);
  }

 private:
  std::vector<uint32_t> neighbors_;
  std::vector<float> distances_;
  size_t rows_{0};
  size_t neighbors_per_query_{0};
};

}  // namespace datasets
