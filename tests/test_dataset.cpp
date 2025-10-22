#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <unistd.h>

// Cole Foster
// written with help of GPT-5

#include <cstdio>
#include <string>

#include "dataset.hpp"
#include "doctest.h"

using namespace swarm;

static std::string capture_print_info_output(const Dataset& ds) {
  fflush(stdout);
  int stdout_fd = fileno(stdout);
  int saved_stdout = dup(stdout_fd);
  FILE* tmp = tmpfile();
  REQUIRE(tmp != nullptr);
  int tmp_fd = fileno(tmp);
  REQUIRE(dup2(tmp_fd, stdout_fd) != -1);

  ds.print_info();

  fflush(stdout);
  fseek(tmp, 0, SEEK_SET);
  std::string out;
  char buf[256];
  while (size_t n = fread(buf, 1, sizeof(buf), tmp)) {
    out.append(buf, buf + n);
  }
  dup2(saved_stdout, stdout_fd);
  close(saved_stdout);
  fclose(tmp);
  return out;
}

TEST_CASE("Dataset constructed from raw pointer copies data and reports info") {
  const size_t dim = 3;
  const size_t n = 2;
  data_t src[n * dim] = {1.0f, 2.0f, 3.0f, 4.5f, 5.5f, 6.5f};

  Dataset ds(src, dim, n, DistanceType::L2);

  // Verify print output has expected fields and values
  std::string out = capture_print_info_output(ds);
  CHECK(out.find("Dataset Information") != std::string::npos);
  CHECK(out.find("* dataset: given") != std::string::npos);
  CHECK(out.find("* dimension: 3") != std::string::npos);
  CHECK(out.find("* dataset_size: 2") != std::string::npos);
}