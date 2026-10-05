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
candidate for `d_k`. Swarm search uses the minimum worker-local kth distance.
Workers publish that value to one cache-line-isolated atomic with a monotonic
atomic-min operation. Relaxed reads may be stale, but a stale value is only
larger, so it can cause extra traversal without terminating early. Adaptive
pruning retains each worker's first `k` candidates. The implementation uses the
distance reported by the configured metric; L2 currently reports squared
Euclidean distance.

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
selected value. `scripts/test-adaptive.sh` sweeps gamma without rebuilding.

#### Work stealing

Pass `--work_stealing` to allow a worker that reaches its fixed-width or
adaptive stopping condition to help another worker in the same team. One idle
worker at a time polls active workers in round-robin order beginning with its
successor. Other idle workers park. The thief claims the closest unexplored
candidate outside the victim's first `k` positions. Adaptive search checks the
team threshold before claiming and again after insertion; a candidate rejected
by the second check stays marked but its neighbors are not expanded.

Beam owners have priority over thieves. Owners announce that they need their
beam before locking it; thieves only use `try_lock` and abandon a claim if the
owner requests access. A successful thief hands the polling role to one parked
worker. When every worker is idle, the team announces completion and wakes all
waiters. Work stealing is disabled by default, and the disabled search path
does not acquire beam locks.
