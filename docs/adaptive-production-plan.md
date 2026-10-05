# Adaptive search production design

This branch contains the production adaptive-search path. The experimental
history remains on `debug-adaptive-stealing`; experimental commits must not be
merged wholesale into this branch.

## Production surface

Production supports fixed-width swarm search and distance-adaptive swarm
search. Adaptive search has one threshold rule: the minimum worker-local kth
distance. Work stealing is a runtime on/off option and has one policy: eligible,
owner-priority stealing.

The production implementation intentionally has no threshold-mode selector,
alternate stealing policy, steal budget, ranked per-worker table, threshold
scratch buffer, per-worker raw metrics runner, or diagnostic hot-path timing.
Normal benchmark reporting retains recall, throughput, distance computations,
hops, and query latency.

## Team threshold

`TeamThreshold` owns one cache-line-isolated `std::atomic<float>`. It is reset
to infinity for every query. Each worker publishes its local kth distance with
a relaxed atomic-min operation and reads the team value with a relaxed load.
The value only decreases. A stale load is therefore a larger, looser bound: it
may cause extra traversal but cannot terminate search early.

An adaptive worker expands candidate `x` only while

```text
d(query, x) <= (1 + gamma) * team_kth_distance
```

## Work stealing

`WorkStealingState` is separate from `TeamThreshold`. It owns per-worker atomic
idle flags, non-owning beam views, one coordination mutex, one condition
variable, and mutex-guarded idle-count, thief-role, and termination state.

Exactly one idle worker polls victim beams; other idle workers park. Victims
are visited cyclically starting with the next worker. A thief skips idle victims
and owners requesting their beam, uses only `try_lock`, and never claims from
the protected top-k prefix. A successful claim releases the thief role and
wakes one waiter. Final completion occurs only when every worker is idle and
wakes all waiters.

Adaptive steal eligibility is checked immediately before marking the victim
candidate using a fresh team-threshold load. After insertion, the thief reloads
the threshold. If the candidate is no longer eligible, it remains marked but
its neighbors are not expanded. Fixed-width stealing has no distance threshold.
An unsuccessful thief yields briefly and then uses bounded microsecond backoff.

The non-stealing specialization does not acquire beam locks.

## Validation scope

Local acceptance covers threshold reset and concurrent publication, fixed and
adaptive search with one and multiple workers, stealing off and on, protected
prefixes, both eligibility checks, sorted unique results, and completion for
balanced, imbalanced, unstealable, and single-worker workloads. The focused
stealing test is repeated and run under ThreadSanitizer.

Performance validation uses 12 and 24 workers. Compare fixed gamma first, then
match recall. Commit `123d78f` is the experimental reference for MIN_K eligible
stealing. The recorded reference points are:

- 12 workers: recall 0.98996, about 7,708.5 distances/query and 10,951.5 QPS.
- 24 workers: recall 0.99018, about 9,270.2 distances/query and 5,368.1 QPS.

Cross-NUMA 48-worker validation is outside this cleanup.

## Future experiment

Idle exact refinement belongs on a branch derived from
`debug-adaptive-stealing`, not production. A parked worker may snapshot
available top-k beam prefixes with owner-priority `try_lock` and atomically
lower the shared team threshold when at least k candidates are available. No
deduplication is required: normal discoveries use the shared visited set,
stealing copies only candidates outside the donor top-k, and sorted insertion
cannot promote the donor copy into that prefix.
