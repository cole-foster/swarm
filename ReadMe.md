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
and fixed thread configuration. Detailed profiling is enabled by default;
pass `--no-profile` to measure throughput and latency without fine-grained
timing.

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
`visited_list_ns_per_attempt` provides the directly comparable per-operation
cost for Swarm's shared `TagArrayShared` and Beam Search's private `TagArray`.
`other_compute_ms` is residual worker time after distance evaluation,
visited-list access, beam management, tally atomics, merge lock waiting, merge
work, and barrier waiting; it primarily contains graph access and loop/control
work.

Fine-grained timing reads perturb short operations, especially atomics. Use
the detailed profile for attribution and work counts, and use an uninstrumented
run plus system profiling tools when reporting absolute production latency.

#### Running the Beam Search baseline

`run_beam` uses the same traversal, start nodes, beam capacity, step limit,
neighbor limit, result ordering, and core pinning as single-stage Swarm Search.
Each query uses a private non-atomic `TagArray` and the standard beam-position
termination rule.

```bash
build/scripts/run_beam \
  -D MSSPACEV10M \
  -P /path/to/base.i8bin \
  -Q /path/to/query.i8bin \
  --gt_path /path/to/groundtruth.bin \
  --gn VAMANA \
  -G /path/to/graph \
  -k 10 -T 1000 \
  -n 24 -b 64 \
  --warmup_queries 100 \
  -o results/msspacev-beam.csv
```

`-n` is the number of independent one-thread queries processed concurrently.
For a throughput comparison, set it to the same total core count as
`num_threads_per_team * num_teams` in the Swarm Search run.

Detailed timing is disabled by default so the command can be used for absolute
throughput and latency comparisons. Add `--profile` to separately time distance
computations, private `TagArray` operations, and beam operations. The output
also reports visited-list attempts, collisions, and nanoseconds per attempt.
Work counters and timers are accumulated in worker-local storage in both modes
and published once per query.
