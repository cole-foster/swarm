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

#### Profiling single-stage swarm search

`run_profiling` calls `SwarmSearch::search()` directly with a fixed beam width
and fixed thread configuration. Detailed profiling is opt-in and does not run
during the normal `run_swarm` benchmark.

```bash
scripts/run-profiling.sh \
  -D MSSPACEV10M \
  -P /path/to/base.i8bin \
  -Q /path/to/query.i8bin \
  --gt_path /path/to/groundtruth.bin \
  --gn VAMANA \
  -G /path/to/graph \
  -k 10 -T 1000 \
  -m 8 -t 1 -b 64 \
  --warmup_queries 100 \
  -o results/msspacev-profile
```

```bash
scripts/run-profiling.sh \
  -D MSSPACEV10M \
  -P /users/cfoste18/data/cfoste18/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_10000000 \
  -Q /users/cfoste18/data/cfoste18/datasets/MSSPACEV1B/query.i8bin \
  --gt_path /users/cfoste18/data/cfoste18/datasets/MSSPACEV1B/msspacev-gt-10M \
  --gn VAMANA \
  -G /users/cfoste18/data/cfoste18/swarm/graphs/MSSPACEV10M-Vamana-R-64-L-128-a-1.1-two_pass-1.graph \
  -k 10 -T 100 \
  -m 8 -t 1 -b 16 \
  --warmup_queries 100 \
  -o results/msspacev-profile
```



This writes:

- `*-summary.csv`: configuration, recall, throughput, latency percentiles,
  mean work per query, and aggregate worker-time percentages.
- `*-queries.csv`: team latency and work summed across the participating
  threads for each query.
- `*-threads.csv`: per-query, per-thread phase times, cost times, and work
  counts.

`explored_nodes` counts graph nodes expanded by a worker. `visited_nodes`
counts successful claims in the team-shared visited set, while
`visited_attempts` includes both successful claims and collisions.
`other_compute_ms` is residual worker time after distance evaluation, atomics,
merge lock waiting, merge work, and barrier waiting; it primarily contains
graph access, beam operations, and loop/control work.

Fine-grained timing reads perturb short operations, especially atomics. Use
the detailed profile for attribution and work counts, and use an uninstrumented
run plus system profiling tools when reporting absolute production latency.
