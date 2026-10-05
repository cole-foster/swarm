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

#### Search termination

Search uses the fixed beam-width stopping condition by default. Pass a gamma in
`[0, 1]` to either executable to enable adaptive distance termination:

```sh
build/scripts/run_swarm ... --gamma 0.2
build/scripts/run_beam ... --gamma 0.2
```

In adaptive mode, the next candidate `x_c` is explored while
`d(Q, x_c) <= (1 + gamma) d_k`. Standalone beam search uses its own kth
candidate for `d_k`. Swarm search defaults to the `BEST` decentralized bound
and can select a bound at runtime:

```sh
build/scripts/run_swarm ... --gamma 0.2 --threshold_mode BEST
```

The supported swarm modes are `OWN_K` (the worker's kth distance), `MIN_K`
(the minimum kth distance across workers), `MAX_KW` (the maximum worker-local
distance at rank `ceil(k / workers)`, capped by the requesting worker's own kth
distance), and `BEST` (the minimum of `MIN_K` and `MAX_KW`). `RANK` generalizes
these bounds: for each useful contributor count `m`, it selects the mth-smallest
worker distance at local rank `ceil(k / m)` and uses the minimum selected value.
`EXACT` selects the kth-smallest distance from all published worker prefixes.
The values may be stale while workers run, but remain conservative because
each local rank only decreases.

The per-worker `MAX_KW` cap allows an ongoing worker to terminate even when an
already-idle worker ended with a distant local rank. Adaptive pruning always
retains each worker's first `k` candidates so published ranks remain monotonic;
candidates beyond both the current threshold and this ranked prefix are
discarded. The implementation uses the distance reported by the configured
metric; L2 currently reports squared Euclidean distance.

Use `--vec_g 0.0 0.1 0.2` to benchmark several gamma values. `--gamma` and
`--vec_g` are mutually exclusive, and adaptive options cannot be combined with
`--vec_b` because beam width does not bound an adaptive search.

With a positive target recall, `--gamma` supplies the initial adaptive probe.
The driver first evaluates gamma zero and the supplied value. If the probe is
infeasible, it doubles gamma until it finds a feasible upper bound or reaches
one. It then binary-searches only the resulting bracket with tolerance `0.001`
and chooses the smallest feasible upper bound. Gamma zero is returned
immediately when feasible; if gamma one misses the target, the driver reports
that the target is unreachable and records the gamma-one boundary measurement.
Each evaluated gamma and recall, plus the final selected pair, is printed. A
target recall of zero evaluates the supplied gamma directly. Use `--vec_g` to
bypass optimization and evaluate explicit gamma values.

Result CSVs use a `beam_width` parameter column for standard runs and a `gamma`
parameter column for adaptive runs. Each row records the optimized or explicitly
selected value. Adaptive swarm result identifiers also record the threshold
mode. `scripts/test-adaptive.sh` sweeps all six modes without rebuilding.

#### Work stealing

Pass `--work_stealing` to allow a worker that reaches its fixed-width or
adaptive stopping condition to help another worker in the same team. An idle
worker polls active workers in round-robin order beginning with its successor
and claims the closest unexplored candidate outside the victim's first `k`
positions. The candidate remains in the victim beam marked explored, while the
thief copies it into its own beam and expands it using its own current threshold.

Beam owners have priority over thieves. Owners announce that they need their
beam before locking it; thieves never wait for a beam lock and abandon a claim
if the owner requests access. When every worker is idle, one coordinated
all-done decision terminates the team. Work stealing is disabled by default,
and the disabled search path does not acquire beam locks.

#### Per-worker metrics

Per-query, per-worker distance counts and search latency are available in a
separate instrumented build:

```sh
cmake -S . -B build-worker-metrics \
  -DRECORD_WORKER_METRICS=ON \
  -DSWARM_ENABLE_TESTS=ON
cmake --build build-worker-metrics -j
ctest --test-dir build-worker-metrics --output-on-failure
```

Run `build-worker-metrics/scripts/run_swarm_metrics` with the same arguments as
`run_swarm`. The runner prints mean and critical-worker latency, pooled
within-query standard deviations, and p50/p95 distance and latency imbalance
for each saved search configuration. Timing covers `swarm_init_beam_()` and
`internal_swarm_search_()` but excludes barriers and result merging. Builds
without `RECORD_WORKER_METRICS` do not allocate or collect these records.
