# Reimplementing two-stage Swarm search

This guide records the design that was decommissioned in
`src/swarm-search/old/swarm-search-two-stage.cpp.old`. It is intended as a map
for rebuilding two-stage search on top of the current `SearchBeam`, CAS visited
bitset, and k-way merge rather than restoring the old implementation verbatim.

Two-stage search is different from two-graph search. Both stages of the former
use the main graph. The first stage is made sparse by inspecting only a limited
prefix of each node's neighbor list. Its results are optionally redistributed
among the workers before an ordinary full-graph search. Two-graph search instead
requires a separate top-layer graph.

## Search parameters to restore

Add the following fields to `SwarmSearchParams` when two-stage search is
reintroduced:

- `k_top`: number of first-stage candidates retained by each worker. Normal
  search currently also uses this name while initializing its start beam, so
  decide whether to share it or introduce a clearer `initial_beam_size` first.
- `beam_width_top`: maximum first-stage beam position to expand.
- `max_steps_top`: maximum number of first-stage expansions.
- `max_neighbors_top`: maximum number of neighbors inspected per first-stage
  expansion. The archived implementation takes the first neighbors in graph
  order.
- `max_tally_top`: optional team-wide first-stage termination threshold, with
  zero meaning that only `beam_width_top` controls termination.
- A redistribution policy. The old `type_starts` values were `0` for no
  redistribution, `1` for full striped redistribution, and `2` for dynamic
  assignment. Prefer a named enum when rebuilding this interface.
- An optional first-stage enable flag corresponding to the old `search_top`.
  The old `search_bottom` field was not actually consulted by the archived
  worker and need not be restored unless skipping the second stage is useful.

The old header also contained `num_threads_top`, but the archived implementation
did not use it. Do not restore it without defining distinct first-stage worker
semantics.

## Per-worker and per-team state

The normal thread context already provides the worker ID, team ID, owning
`ThreadPool`, and a reusable `SearchBeam`. A future implementation can reuse the
same worker beam across stages: run the first stage, select or redistribute new
start candidates, reset its marks, and then run the second stage. A separate
per-worker top beam is only necessary if both stage outputs must coexist.

Each team additionally needs:

- Its existing barrier, query ID, shared `AtomicVisitedBitset`, bottom-stage
  tally, worker-beam views, and merge workspace.
- A first-stage atomic tally corresponding to the old `team_tally_top_`.
- Temporary storage for combining first-stage results before redistribution.
  The old code used a mutex-protected shared `Beam`. A new implementation should
  preferably use the current deferred k-way merge after a barrier, avoiding
  worker-side locking.
- A way to publish each worker's redistributed start candidates before the
  second stage. This can be the worker's cleared `SearchBeam` if all workers are
  separated by barriers.

If a mutex-protected shared beam is restored for simplicity, restore a
per-team mutex and accumulator and size the accumulator for the number of top
candidates that may be contributed by all workers. This is faithful to the old
design but is not the preferred final implementation.

## Functions to restore

The public entry point was:

```cpp
void search_two_stage(const std::vector<const data_t*>& queries,
                      std::vector<std::vector<pair_t>>& results,
                      std::vector<double>& latencies);
```

It validated that the pthread pool existed and dispatched the batch to a
two-stage team worker. Reintroduce either a dedicated `thread_main_two_stage`
entry point or, if the normal worker loop has since been made configurable, a
small shared batch scheduler with distinct single-stage and two-stage query
kernels.

The first-stage traversal needs equivalents of:

```cpp
void swarm_search_sparse_(const data_t* query, SearchBeam& beam,
                          ThreadContext& context) const;
bool check_termination_sparse_(size_t beam_position) const;
bool check_termination_sparse_(size_t beam_position,
                               std::atomic<int>& team_tally,
                               bool& worker_has_tallied) const;
```

The archived versions returned `Beam` by value. Prefer modifying the reusable
`SearchBeam` in place, as normal search does. The existing beam-initialization,
distance, graph-neighbor, and bottom-stage traversal helpers can be reused.

If stage-specific metrics are still wanted, restore counters for first-stage
hops and distance computations. Also include those values in the overall
counters exactly once.

## First-stage traversal

For each worker:

1. Initialize its beam from that worker's assigned start nodes.
2. Resize the beam to at least `k_top` and the desired first-stage working
   capacity. The old implementation used `max(k_top, 2 * beam_width_top)`.
3. Claim the initial beam IDs in the team's shared visited list and reset the
   beam's expansion marks.
4. Repeatedly take the nearest unexpanded candidate.
5. Stop when the beam is exhausted, `max_steps_top` is reached, or the
   first-stage beam/tally termination condition fires.
6. Read the current node's main-graph adjacency list and inspect at most
   `max_neighbors_top` neighbors.
7. For each neighbor successfully claimed through the shared CAS bitset,
   compute its distance and insert it into the worker's beam.
8. Retain the closest `k_top` candidates for redistribution.

The team tally follows the bottom-stage scheme: once a worker reaches
`beam_width_top`, it increments the first-stage tally once. Search terminates
when the tally reaches `max_tally_top`. With a zero threshold, each worker stops
solely according to its own beam position.

## Redistribution

The archived implementation supported three policies:

### No redistribution

Each worker keeps its own first-stage results as the start beam for the full
search. A barrier is still required before any shared visited-list reset.

### Full redistribution

Merge all sorted first-stage worker beams into one sorted, unique team result.
Worker `w` then receives positions

```text
w, workers_per_team + w, 2 * workers_per_team + w, ...
```

up to the requested number of starts. This stripes candidates by rank so every
worker receives a mixture from the global first-stage result. Clear each worker
beam before inserting these candidates and mark them unexpanded.

### Dynamic redistribution

The old implementation locked a shared beam and let each worker take and mark
its next unassigned candidate. If this policy is restored, explicitly handle an
exhausted shared beam and ensure every worker receives either a valid candidate
or an empty start set. A precomputed atomic cursor over the merged top result is
simpler than mutating candidate flags under a mutex.

## Transition between stages

The shared visited list must be cleared after every worker has finished the
first stage and before any worker begins the full-graph stage. Use this sequence:

1. Barrier after first-stage traversal.
2. Team leader merges first-stage results and prepares redistributed starts.
3. Barrier after redistribution data is ready.
4. Team leader resets the shared visited bitset and the bottom-stage tally.
5. Barrier after reset.
6. Workers populate/reset their local beams and begin the full search.

These barriers should be explicit. The archived dynamic policy used a sentinel
in `team_tally_top_` to arrange a one-time reset but did not provide as clear a
boundary before bottom-stage traversal; copying that code directly risks one
worker starting the second stage while another is still transitioning.

## Full search and final merge

Run the same full-graph traversal used by normal `search()`, with the
redistributed candidates as its initial beam. Workers share the newly cleared
CAS bitset, use the normal beam width, step, neighbor, and tally parameters, and
retain their nearest `k` candidates.

After all workers reach the post-search barrier, use the current top-`k` k-way
merge over their sorted `SearchBeam`s. This replaces the archived design's
mutex-protected insertion into `team_beam_`, preserves unique node IDs, and
stops after producing `k` results.

The team leader stores the result and latency, fetches the next query ID,
resets both stage tallies and the visited list, and then releases the team at a
final barrier.

## Timing and correctness checks

For consistency with current `search()`, measure the complete per-query cost,
including visited-list reset, stage transition, redistribution, and final
merge. The archived implementation started timing after initial setup, so its
latencies should not be compared directly without aligning the boundaries.

Add tests covering:

- One worker with no redistribution, compared with normal full search.
- Multiple workers for every redistribution policy.
- Fewer merged top candidates than workers.
- Duplicate start IDs and duplicate candidates across worker beams.
- `max_tally_top == 0` and a nonzero team threshold.
- `search_top == false`, if that option is restored.
- Sorted, unique final results of size at most `k`.
- Repeated queries to catch missing bitset, tally, beam-mark, or barrier resets.

Run these tests repeatedly under ThreadSanitizer when practical. Also benchmark
the stage boundary across NUMA configurations: the shared bitset, merged top
results, and barriers can all become cross-node traffic.
