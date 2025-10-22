# Swarm Search: Low-Latency Parallel Graph-Based Search

#### Getting Started
Need to have:
- CMake >= 3.15
  
Compile: `cmake -S . -B build` and then `cd build` and `make -j`

#### Running tests
- Using [doctest](https://github.com/doctest/doctest/tree/master) for unit testing 
- compile with test var: `cmake -S . -B build -DSWARM_ENABLE_TESTS=ON`
- build: `cmake --build build -j`
- run tests with CTest: `ctest --test-dir build --output-on-failure`