// Cole Foster

#ifndef RECORD_WORKER_METRICS
#error "main-run-swarm-metrics.cpp requires RECORD_WORKER_METRICS"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <swarm/swarm-search.hpp>
#include <vector>

class ProcessWorkerMetrics {
 public:
  ProcessWorkerMetrics(size_t total_threads, size_t workers_per_team, size_t num_teams, size_t num_queries)
      : total_threads_(total_threads),
        workers_per_team_(workers_per_team),
        num_teams_(num_teams),
        num_queries_(num_queries) {
    if (workers_per_team_ == 0 || num_teams_ == 0 || num_queries_ == 0) {
      throw std::invalid_argument("Worker metrics require at least one worker, team, and query");
    }
    if (workers_per_team_ > std::numeric_limits<size_t>::max() / num_teams_ ||
        total_threads_ != workers_per_team_ * num_teams_) {
      throw std::invalid_argument("Worker metrics thread topology is inconsistent");
    }
    if (num_queries_ > std::numeric_limits<size_t>::max() / total_threads_) {
      throw std::length_error("Worker metrics dimensions exceed size_t range");
    }
  }

  void process_and_print(const std::vector<swarm::PerWorkerQueryStats>& stats,
                         const std::string& search_params_id) const {
    const Summary summary = summarize(stats);
    std::printf("Per-worker metrics [%s]:\n", search_params_id.c_str());
    std::printf(" * total_threads=%zu\n", total_threads_);
    std::printf(" * workers_per_team=%zu\n", workers_per_team_);
    std::printf(" * num_teams=%zu\n", num_teams_);
    std::printf(" * num_queries=%zu\n", num_queries_);
    std::printf(" * mean_worker_distances=%.6f\n", summary.mean_worker_distances);
    std::printf(" * mean_worker_latency_us=%.6f\n", summary.mean_worker_latency_us);
    std::printf(" * mean_critical_worker_us=%.6f\n", summary.mean_critical_worker_us);
    std::printf(" * pooled_within_query_distance_sd=%.6f\n", summary.pooled_within_query_distance_sd);
    std::printf(" * pooled_within_query_latency_us_sd=%.6f\n", summary.pooled_within_query_latency_us_sd);
    std::printf(" * distance_imbalance_p50=%.6f\n", summary.distance_imbalance_p50);
    std::printf(" * distance_imbalance_p95=%.6f\n", summary.distance_imbalance_p95);
    std::printf(" * latency_imbalance_p50=%.6f\n", summary.latency_imbalance_p50);
    std::printf(" * latency_imbalance_p95=%.6f\n", summary.latency_imbalance_p95);
    std::fflush(stdout);
  }

 private:
  struct Summary {
    double mean_worker_distances{0.0};
    double mean_worker_latency_us{0.0};
    double mean_critical_worker_us{0.0};
    double pooled_within_query_distance_sd{0.0};
    double pooled_within_query_latency_us_sd{0.0};
    double distance_imbalance_p50{0.0};
    double distance_imbalance_p95{0.0};
    double latency_imbalance_p50{0.0};
    double latency_imbalance_p95{0.0};
  };

  static double percentile(std::vector<double>& values, double percentage) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());

    const double position = std::clamp(percentage, 0.0, 100.0) / 100.0 *
                            static_cast<double>(values.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(position));
    const size_t upper = static_cast<size_t>(std::ceil(position));
    if (lower == upper) return values[lower];

    const double weight = position - static_cast<double>(lower);
    return values[lower] * (1.0 - weight) + values[upper] * weight;
  }

  static double imbalance_ratio(double maximum, double mean) {
    return mean == 0.0 ? 1.0 : maximum / mean;
  }

  size_t active_team_for_query(const std::vector<swarm::PerWorkerQueryStats>& stats, size_t query) const {
    const size_t query_offset = query * total_threads_;
    size_t active_team = num_teams_;

    for (size_t team = 0; team < num_teams_; ++team) {
      const size_t team_offset = query_offset + team * workers_per_team_;
      const bool team_recorded = std::any_of(
          stats.begin() + team_offset, stats.begin() + team_offset + workers_per_team_,
          [](const swarm::PerWorkerQueryStats& record) { return record.latency_nanoseconds != 0; });
      if (!team_recorded) continue;
      if (active_team != num_teams_) {
        throw std::runtime_error("Worker metrics contain multiple active teams for one query");
      }
      active_team = team;
    }

    if (active_team == num_teams_) {
      throw std::runtime_error("Worker metrics contain no active team for a query");
    }

    const size_t active_offset = query_offset + active_team * workers_per_team_;
    for (size_t worker = 0; worker < workers_per_team_; ++worker) {
      if (stats[active_offset + worker].latency_nanoseconds == 0) {
        throw std::runtime_error("Worker metrics contain an incomplete active team");
      }
    }
    return active_team;
  }

  Summary summarize(const std::vector<swarm::PerWorkerQueryStats>& stats) const {
    if (stats.size() != num_queries_ * total_threads_) {
      throw std::invalid_argument("Worker metrics dimensions do not match the search");
    }

    long double sum_distance_means = 0.0;
    long double sum_latency_means = 0.0;
    long double sum_critical_latencies = 0.0;
    long double sum_distance_variances = 0.0;
    long double sum_latency_variances = 0.0;
    std::vector<double> distance_imbalances;
    std::vector<double> latency_imbalances;
    distance_imbalances.reserve(num_queries_);
    latency_imbalances.reserve(num_queries_);

    for (size_t query = 0; query < num_queries_; ++query) {
      const size_t active_team = active_team_for_query(stats, query);
      const size_t offset = query * total_threads_ + active_team * workers_per_team_;
      long double distance_sum = 0.0;
      long double latency_sum_us = 0.0;
      double maximum_distance = 0.0;
      double maximum_latency_us = 0.0;

      for (size_t worker = 0; worker < workers_per_team_; ++worker) {
        const swarm::PerWorkerQueryStats& record = stats[offset + worker];
        const double distances = static_cast<double>(record.distance_computations);
        const double latency_us = static_cast<double>(record.latency_nanoseconds) / 1000.0;
        distance_sum += distances;
        latency_sum_us += latency_us;
        maximum_distance = std::max(maximum_distance, distances);
        maximum_latency_us = std::max(maximum_latency_us, latency_us);
      }

      const double distance_mean =
          static_cast<double>(distance_sum / static_cast<long double>(workers_per_team_));
      const double latency_mean_us =
          static_cast<double>(latency_sum_us / static_cast<long double>(workers_per_team_));
      long double distance_squared_deviations = 0.0;
      long double latency_squared_deviations = 0.0;

      for (size_t worker = 0; worker < workers_per_team_; ++worker) {
        const swarm::PerWorkerQueryStats& record = stats[offset + worker];
        const double distances = static_cast<double>(record.distance_computations);
        const double latency_us = static_cast<double>(record.latency_nanoseconds) / 1000.0;
        const long double distance_delta = distances - distance_mean;
        const long double latency_delta = latency_us - latency_mean_us;
        distance_squared_deviations += distance_delta * distance_delta;
        latency_squared_deviations += latency_delta * latency_delta;
      }

      const long double distance_variance =
          distance_squared_deviations / static_cast<long double>(workers_per_team_);
      const long double latency_variance =
          latency_squared_deviations / static_cast<long double>(workers_per_team_);
      sum_distance_means += distance_mean;
      sum_latency_means += latency_mean_us;
      sum_critical_latencies += maximum_latency_us;
      sum_distance_variances += distance_variance;
      sum_latency_variances += latency_variance;
      distance_imbalances.push_back(imbalance_ratio(maximum_distance, distance_mean));
      latency_imbalances.push_back(imbalance_ratio(maximum_latency_us, latency_mean_us));
    }

    const long double query_count = static_cast<long double>(num_queries_);
    Summary summary;
    summary.mean_worker_distances = static_cast<double>(sum_distance_means / query_count);
    summary.mean_worker_latency_us = static_cast<double>(sum_latency_means / query_count);
    summary.mean_critical_worker_us = static_cast<double>(sum_critical_latencies / query_count);
    summary.pooled_within_query_distance_sd =
        std::sqrt(static_cast<double>(sum_distance_variances / query_count));
    summary.pooled_within_query_latency_us_sd =
        std::sqrt(static_cast<double>(sum_latency_variances / query_count));
    summary.distance_imbalance_p50 = percentile(distance_imbalances, 50.0);
    summary.distance_imbalance_p95 = percentile(distance_imbalances, 95.0);
    summary.latency_imbalance_p50 = percentile(latency_imbalances, 50.0);
    summary.latency_imbalance_p95 = percentile(latency_imbalances, 95.0);
    return summary;
  }

  size_t total_threads_;
  size_t workers_per_team_;
  size_t num_teams_;
  size_t num_queries_;
};

#define SWARM_METRICS_RUNNER
// Share the production runner's CLI and execution flow so metrics runs differ
// only by their compile-time instrumentation and reporting step.
#include "main-run-swarm.cpp"
