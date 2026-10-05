# Adaptive termination and work stealing

## Termination rule

An active adaptive worker expands its next candidate `x` while

```text
d(query, x) <= (1 + gamma) * d_k
```

For swarm search, `d_k` is the minimum worker-local kth distance. Each worker
publishes only its local kth value to one cache-line-isolated aggregate atomic.
Publication is a relaxed atomic minimum and reading is a relaxed load. The
published value decreases monotonically during a query, so a stale read is
safe: it may permit extra work but cannot cause premature termination.

The aggregate is reset to infinity at the start of every query. There are no
ranked worker rows or selection operations on the search hot path.

## Stealing protocol

Work stealing uses the following invariants:

- Each worker has an atomic idle flag. The coordination mutex protects the
  idle count, thief-role flag, and termination flag.
- At most one idle worker polls victims. Other idle workers wait on the team's
  condition variable.
- Victims are polled cyclically beginning with the thief's next worker.
- Beam owners announce intent before locking. Thieves skip announced owners,
  use `try_lock`, and recheck owner intent after locking.
- A thief never claims a candidate in the donor's top-k prefix.
- A successful claim makes the thief active, releases the polling role, and
  wakes one idle worker to continue polling.
- Completion is announced only when all workers are simultaneously idle. The
  final notification wakes every waiter.
- An unsuccessful thief yields for four rounds, then sleeps with exponential
  microsecond backoff capped at 32 microseconds.

The claim and active-state transition are coordinated while the victim beam is
locked. This prevents the victim from becoming idle between a successful claim
and the thief leaving the idle set.

## Eligibility

Fixed-width stealing has no adaptive distance condition. Adaptive stealing
checks eligibility twice:

1. Immediately before the victim candidate is marked, using a current load of
   the shared team threshold. A rejected candidate remains unexplored.
2. After the candidate is inserted into the thief beam and the thief reloads
   the shared threshold. A rejected candidate remains marked but its neighbors
   are not expanded.

The second check covers concurrent threshold tightening between claim and
expansion.

## Performance validation

Production validation targets 12 and 24 workers on one NUMA node. Compare the
cleaned implementation with experimental commit `123d78f` at identical gamma,
then retune gamma and compare at matched recall. Report total distances/query,
recall, throughput, hops, and query latency. Fine-grained diagnostic timing and
the 48-worker cross-NUMA configuration are outside production acceptance.
