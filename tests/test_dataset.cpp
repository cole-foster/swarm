#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <unistd.h>

// Cole Foster
// written with help of GPT-5

#include <cstdio>
#include <string>
#include <vector>

#include <swarm/dataset.hpp>
#include <doctest.h>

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

TEST_CASE("Dataset borrows raw storage and reports info") {
  const size_t n = 2;
  const size_t dim = 3;
  data_t src[n * dim] = {1.0f, 2.0f, 3.0f, 4.5f, 5.5f, 6.5f};

  Dataset ds(src, n, dim, DistanceType::L2);

  // Verify print output has expected fields and values
  std::string out = capture_print_info_output(ds);
  CHECK(out.find("Dataset Information") != std::string::npos);
  CHECK(out.find("* dimension: 3") != std::string::npos);
  CHECK(out.find("* dataset_size: 2") != std::string::npos);
  CHECK(out.find("* distance metric: L2") != std::string::npos);

  src[0] = 9.0f;
  CHECK(ds.get_index_data_ptr(0) == src);
  CHECK(ds.get_index_data_ptr(0)[0] == doctest::Approx(9.0f));
}

TEST_CASE("Distance computations: L2 (squared) and IP (1 - inner product)") {
  const size_t n = 2;
  const size_t dim = 3;
  data_t src[n * dim] = {1.0f, 2.0f, 3.0f, 4.5f, 5.5f, 6.5f};

  // L2 squared distance between v0=[1,2,3] and v1=[4.5,5.5,6.5]
  // diff = [3.5, 3.5, 3.5] -> sumsq = 3 * 12.25 = 36.75
  Dataset ds_l2(src, n, dim, DistanceType::L2);
  float d01_l2 = ds_l2.compute_distance((index_t) 0, (index_t) 1);
  float d10_l2 = ds_l2.compute_distance((index_t) 1, (index_t) 0);
  CHECK(d01_l2 == doctest::Approx(36.75f));
  CHECK(d10_l2 == doctest::Approx(36.75f));

  // IP distance defined as 1 - inner_product
  // dot = 1*4.5 + 2*5.5 + 3*6.5 = 35.0 -> dist = 1 - 35 = -34
  Dataset ds_ip(src, n, dim, DistanceType::IP);
  float d01_ip = ds_ip.compute_distance((index_t) 0, (index_t) 1);
  float d10_ip = ds_ip.compute_distance((index_t) 1, (index_t) 0);
  CHECK(d01_ip == doctest::Approx(-34.0f));
  CHECK(d10_ip == doctest::Approx(-34.0f));
}

TEST_CASE("Dataset rejects unusable views") {
  data_t value = 0.0f;
  CHECK_THROWS_AS(Dataset(nullptr, 1, 1, DistanceType::L2), std::invalid_argument);
  CHECK_THROWS_AS(Dataset(&value, 0, 1, DistanceType::L2), std::invalid_argument);
  CHECK_THROWS_AS(Dataset(&value, 1, 0, DistanceType::L2), std::invalid_argument);
  CHECK_THROWS_AS(Dataset(&value, 1, 1, DistanceType::invalid), std::invalid_argument);
}

TEST_CASE("get_index_data returns exact vector copy") {
  const size_t n = 2;
  const size_t dim = 3;
  data_t src[n * dim] = {1.0f, 2.0f, 3.0f, 4.5f, 5.5f, 6.5f};
  Dataset ds(src, n, dim, DistanceType::L2);

  std::vector<data_t> v0 = ds.get_index_data(0);
  std::vector<data_t> v1 = ds.get_index_data(1);

  REQUIRE(v0.size() == dim);
  REQUIRE(v1.size() == dim);
  for (size_t i = 0; i < dim; ++i) {
    CHECK(v0[i] == doctest::Approx(src[i]));
    CHECK(v1[i] == doctest::Approx(src[dim + i]));
  }
}

// TEST_CASE("create dataset with init constructor") {
//   const size_t n = 2;
//   const size_t dim = 3;
//   data_t src[n * dim] = {1.0f, 2.0f, 3.0f, 4.5f, 5.5f, 6.5f};
//   Dataset ds(n, dim, DistanceType::L2);

//   ds.add_point(0, src);
//   ds.add_point(1, src+1*dim);

//   std::vector<data_t> v0 = ds.get_index_data(0);
//   REQUIRE(v0.size() == dim);
//   for (size_t i = 0; i < dim; ++i) {
//     CHECK(v0[i] == doctest::Approx(src[i]));
//   }
// }
