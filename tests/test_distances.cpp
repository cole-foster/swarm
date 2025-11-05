#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include <swarm/common.hpp> // if data_t is defined here
#include <swarm/distances.hpp>

using namespace swarm;

TEST_CASE("L2Space: zero for identical, monotonic for farther points") {
    const int dim = 3;
    distances::L2Space space(dim);

    auto dist = space.get_dist_func();
    auto param = space.get_dist_func_param();

    data_t a[3] = {1.f, 2.f, 3.f};
    data_t b[3] = {4.f, 6.f, 3.f};     // farther than a from itself
    data_t c[3] = {10.f, 10.f, 10.f};  // even farther

    CHECK(dist(a, a, param) == doctest::Approx(0.f));
    CHECK(dist(a, b, param) > 0.f);
    CHECK(dist(a, c, param) > dist(a, b, param));

    // data size should match dim * sizeof(data_t)
    CHECK(space.get_data_size() == sizeof(data_t) * static_cast<size_t>(dim));
}

TEST_CASE("InnerProductSpace: larger self inner-product than with other") {
    const int dim = 3;
    distances::InnerProductSpace space(dim);

    auto ip = space.get_dist_func();
    auto param = space.get_dist_func_param();

    data_t a[3] = {1.f, 2.f, 3.f};
    data_t b[3] = {1.f, 0.f, 0.f};

    // Inner product with itself should be >= with some other vector
    CHECK(ip(a, a, param) == doctest::Approx(-13.f));
    CHECK(ip(a, b, param) == doctest::Approx(0.f));
    CHECK(space.get_data_size() == sizeof(data_t) * static_cast<size_t>(dim));
}