#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <cstdio>

namespace helper {

std::string filename_stem(const std::string& path) {
  return std::filesystem::path(path).stem().string();
}

// MARK: RESULTS HOLDER
/* */

struct Results {

  std::string dataset_name = "";
  size_t k = 0;
  double target_recall = 0.0;
  std::string index_name = "";
  std::string search_name = "";
  std::string file_path = "";
  size_t threads_per_query = 1;
  std::string search_parameter_name = "beam_width";
  double search_parameter_value = 0.0;

  Results() {};
  Results(const std::string& dataset_name1, size_t k1, double target_recall1, const std::string& index_name1, 
        const std::string& search_name1, const std::string& extra1="",
        bool combine_target_recalls=false) {

    dataset_name = dataset_name1;
    k = k1;
    target_recall = target_recall1;
    index_name = index_name1;
    search_name = search_name1;
    file_path = dataset_name + "-k-" + std::to_string(k);
    if (!combine_target_recalls) {
      file_path += "-r-" + std::to_string(target_recall);
    }
    file_path += "_" + index_name + "_" + search_name;
    if (extra1 != "") {
      file_path = file_path + "_" + extra1; 
    }
    file_path += "_" + current_timestamp();
    file_path += ".csv";
  };

  /* get timestamp for unique files */
  static std::string current_timestamp() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);

    std::tm tm{};
  #ifdef _WIN32
    localtime_s(&tm, &t);
  #else
    localtime_r(&t, &tm);
  #endif

    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y-%m-%d_%H-%M-%S");
    return oss.str();
  }

  std::string save_dir = ""; // change if desired

  // results of the search
  std::vector<double> latencies;

  // metrics
  double latency_1 = 0.0;
  double latency_5 = 0.0;
  double latency_10 = 0.0;
  double latency_25 = 0.0;
  double latency_50 = 0.0;
  double latency_75 = 0.0;
  double latency_90 = 0.0;
  double latency_95 = 0.0;
  double latency_99 = 0.0;
  double throughput = 0.0;
  double ave_recall = 0.0;
  double ave_distances = 0.0;
  double ave_hops = 0.0;
  double ave_distances_top = 0.0;
  double ave_hops_top = 0.0;

  // compute latency percentiles
  void compute_latency_percentiles() {
    latency_1 = percentile(latencies, 1.0);
    latency_5 = percentile(latencies, 5.0);
    latency_10 = percentile(latencies, 10.0);
    latency_25 = percentile(latencies, 25.0);
    latency_50 = percentile(latencies, 50.0);
    latency_75 = percentile(latencies, 75.0);
    latency_90 = percentile(latencies, 90.0);
    latency_95 = percentile(latencies, 95.0);
    latency_99 = percentile(latencies, 99.0);
  }

  // init the file and write the header
  std::string init_results_file(std::string save_dir = "") {
    if (save_dir != "") {
      file_path = save_dir + file_path;
    }

    // init and write header
    std::ofstream out(file_path, std::ios::out);
    if (!out.is_open()) throw std::runtime_error("results init path not working");
    std::string header = std::string("Dataset, T, k, target_recall, index, search, search_params_id,threads_per_query,")
                + search_parameter_name + ","
                + std::string("recall, throughput, distances, hops, latency, ")
                + std::string("latency_1; latency_5; latency_10; latency_25; latency_50; latency_75; latency_90; latency_95; latency_99");
    out << header << "\n";
    return header;
  }

  // save a row of results
  std::string save_results_row(std::string search_params_id) {

    // create string for the row
    std::ostringstream oss;
    oss << dataset_name << "," << latencies.size() << "," << k << ","
        << std::fixed << std::setprecision(6) << target_recall << "," 
        << index_name << "," << search_name << "," << search_params_id << ","
        << threads_per_query << "," << search_parameter_value << ","
        << ave_recall << "," << throughput << ","
        << ave_distances << "," << ave_hops << ","
        << latency_50 << "," 
        << latency_1 << ";" << latency_5 << ";" << latency_10 << ";" 
        << latency_25 << ";" << latency_50 << ";" << latency_75 << ";" 
        << latency_90 << ";" << latency_95 << ";" << latency_99;
    std::string row_str = oss.str();

    // save to file
    std::ofstream out(file_path, std::ios::app);
    if (!out.is_open()) throw std::runtime_error("results save path not working");
    out << row_str << "\n";
    return row_str;
  }

  std::string save_results_row_2stage(std::string search_params_id) {

    // create string for the row
    std::ostringstream oss;
    oss << dataset_name << "," << latencies.size() << "," << k << ","
        << std::fixed << std::setprecision(6) << target_recall << "," 
        << index_name << "," << search_name << "," << search_params_id << ","
        << threads_per_query << "," << search_parameter_value << ","
        << ave_recall << "," << throughput << ","
        << ave_distances << "," << ave_hops << ","
        << latency_50 << "," 
        << latency_1 << ";" << latency_5 << ";" << latency_10 << ";" 
        << latency_25 << ";" << latency_50 << ";" << latency_75 << ";" 
        << latency_90 << ";" << latency_95 << ";" << latency_99 << ","
        << ave_distances_top << "," << ave_hops_top;
    std::string row_str = oss.str();

    // save to file
    std::ofstream out(file_path, std::ios::app);
    if (!out.is_open()) throw std::runtime_error("results save path not working");
    out << row_str << "\n";
    return row_str;
  }

 private:
  static double percentile(const std::vector<double>& values, double pct) {
    if (values.empty()) return 0.0;

    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());

    const double p = std::clamp(pct, 0.0, 100.0) / 100.0;
    const double pos = p * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));

    if (lo == hi) return sorted[lo];
    const double alpha = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - alpha) + sorted[hi] * alpha;
  }
};


// MARK: OPT
/* binary search */
template <class EvalRecall>
size_t optimize_V(EvalRecall eval_recall, double target_recall, size_t V, size_t min_V, size_t max_V) {
  V = std::clamp(V, min_V, max_V);

  /* Helper lambda function: binary search within [lo, hi] */
  auto binary_search = [&](size_t lo, size_t hi) -> size_t {
    if (eval_recall(lo) >= target_recall) return lo;
    while (hi - lo > 1) {
      int mid = lo + (hi - lo) / 2;
      if (eval_recall(mid) >= target_recall) {
        hi = mid;  // can still meet target, try smaller
      } else {
        lo = mid;  // too small, move up
      }
    }
    return hi;  // hi is the smallest that works
  };

  // Case 1: starting size already good → decrease beam width
  double r = eval_recall(V);
  size_t best_V;
  if (r >= target_recall) {
    size_t hi = V;
    size_t lo = std::max(min_V, hi / 2);

    // Exponential search downward to find lower bound
    r = eval_recall(lo);
    while (lo > min_V && r >= target_recall) {
      hi = lo;
      lo = std::max(min_V, lo / 2);
      r = eval_recall(lo);
    }

    // Now [lo, hi] brackets the solution (or lo == min_V)
    // If even min_beam works, that’s the answer.
    if (lo == min_V && r >= target_recall) {
      return min_V;
    }

    /* binary search */
    best_V = binary_search(lo, hi);
  }
  // Case 2: starting beam not good enough → increase beam width
  else {
    size_t lo = V;
    size_t hi = std::min(max_V, std::max(V * 2, V + 1));

    // Exponential search upward to find upper bound
    r = eval_recall(hi);
    while (hi <= max_V && r < target_recall) {
      lo = hi;
      if (hi == max_V) break;
      hi = std::min(max_V, hi * 2);
      r = eval_recall(hi);
    }

    // If even max_V doesn't reach target, fail.
    if (hi == max_V && r < target_recall) {
      return max_V;
    }

    /* binary search */
    best_V = binary_search(lo, hi);
  }

  return best_V;
}

struct GammaOptimizationResult {
  float gamma{0.0f};
  double recall{0.0};
};

// Find the smallest known gamma in [0, 1] whose recall meets the target.
template <class EvalRecall>
std::optional<GammaOptimizationResult> optimize_gamma(
    EvalRecall eval_recall, double target_recall, float initial_gamma,
    float tolerance = 0.001f) {
  if (!(tolerance > 0.0f)) {
    throw std::invalid_argument("gamma tolerance must be greater than zero");
  }
  if (!(initial_gamma > 0.0f && initial_gamma <= 1.0f)) {
    throw std::invalid_argument("initial gamma must be in (0, 1]");
  }

  float last_gamma = std::numeric_limits<float>::quiet_NaN();
  double last_recall = 0.0;
  auto evaluate = [&](float gamma) {
    last_gamma = gamma;
    last_recall = eval_recall(gamma);
    std::printf("Gamma: %.6f, Recall: %.6f\n", gamma, last_recall);
    std::fflush(stdout);
    return last_recall;
  };

  float lower_bound = 0.0f;
  const double recall_at_zero = evaluate(lower_bound);
  if (recall_at_zero >= target_recall) {
    std::printf("Selected gamma: %.6f, Recall: %.6f\n", lower_bound,
                recall_at_zero);
    std::fflush(stdout);
    return GammaOptimizationResult{lower_bound, recall_at_zero};
  }

  float upper_bound = initial_gamma;
  double upper_recall = evaluate(upper_bound);
  while (upper_recall < target_recall && upper_bound < 1.0f) {
    lower_bound = upper_bound;
    upper_bound = std::min(1.0f, upper_bound * 2.0f);
    upper_recall = evaluate(upper_bound);
  }

  if (upper_recall < target_recall) {
    std::fprintf(stderr,
                 "Target recall %.6f is unreachable for gamma in [0.000000, 1.000000]; "
                 "recall at gamma 1.000000 is %.6f\n",
                 target_recall, upper_recall);
    return std::nullopt;
  }

  while (upper_bound - lower_bound > tolerance) {
    const float midpoint = lower_bound + (upper_bound - lower_bound) / 2.0f;
    const double midpoint_recall = evaluate(midpoint);
    if (midpoint_recall >= target_recall) {
      upper_bound = midpoint;
      upper_recall = midpoint_recall;
    } else {
      lower_bound = midpoint;
    }
  }

  // Leave the caller's measured search state at the selected feasible gamma.
  if (last_gamma != upper_bound) upper_recall = evaluate(upper_bound);
  std::printf("Selected gamma: %.6f, Recall: %.6f\n", upper_bound,
              upper_recall);
  std::fflush(stdout);
  return GammaOptimizationResult{upper_bound, upper_recall};
}

};  // namespace helper
