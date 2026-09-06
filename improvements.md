# Remaining data, storage, and NUMA improvements

## Completed

- Replaced the hard-coded dataset registry with path-based loading. The runners
  accept base-vector, query, ground-truth, and graph paths together with the
  input type and `l2`/`ip` space.
- Added separate move-only owners for base vectors, queries, and ground truth.
  `swarm::Dataset` remains a non-owning search view and never owns queries or
  ground truth.
- Added bounded parallel loading for `float`, `int8`, and `uint8` vectors.
  Byte inputs are converted directly into the final float matrix in blocks,
  without creating a second full-size dataset.
- Added first-touch placement for base/query matrices and graphs. Loader workers
  are pinned using the same worker-number-to-CPU-number convention as search.
- Added first-touch initialization for search state. Each pinned worker creates
  its own thread context and beam, while each pinned team leader creates the
  team's visited bitset, barriers, tally, query state, beam views, and merge
  workspace.
- Replaced indirect distance dispatch with compact inline L2 and inner-product
  kernels. Runtime metric selection occurs outside the hot traversal, with
  AVX-512 used when compiled for it and a scalar fallback otherwise.
- Removed the unused DEG graph path and obsolete duplicate distance/dataset
  headers.

## Remaining priorities

### Consensus-Based Termination
Need to improve the consensus-based termination. It should work-- beam size significantly decreases-- but the doubling of max beam width hurts the sorting/queue maintanence costs. Need to find a better solution, e.g., adding some % of additional beam width (say, 20%), increasing b=10 to b=12 or b=100 to b=120. Figure out a good plan, need to improve this. 

### Two-Stage Search
Need to re-add the two-stage search. Also consider other approaches, investigate different start node selection approaches. 


### 1. Validate placement and establish performance baselines

The first-touch mechanisms are implemented, but their page placement and
end-to-end benefit still need systematic measurement.

- Record load time, peak RSS, QPS, p50/p95/p99 latency, recall, distance count,
  and graph-hop count for repeatable configurations.
- Compare the default policy, the internal first-touch implementation, a
  single-node run, and `numactl --interleave=all`.
- Inspect `/proc/<pid>/numa_maps`, `numastat -p`, or equivalent counters to
  confirm that shared vector and graph pages are distributed as intended and
  team-private pages are local to their leaders.
- Run multiple repetitions and report medians and variability. Low-level
  comparisons should use fixed beam widths so the amount of graph work remains
  comparable.
- Add small loader and distance benchmarks for representative dimensions and
  both metrics. Loader tests should verify that temporary storage is bounded by
  the configured blocks rather than dataset size.

### 2. Make CPU placement topology-aware

The current implementation deliberately mirrors the existing search policy:
worker `i` is pinned to CPU `i`. This is simple and correct for the evaluation
machine when all CPUs are available, but it does not discover the process's
allowed CPU set or NUMA topology.

- Enumerate allowed CPUs and their NUMA nodes instead of assuming consecutive
  CPU IDs beginning at zero.
- Keep all workers in a team on one NUMA node when possible, and log the final
  worker-to-CPU-to-node map.
- Define a policy for a team that must cross nodes. Its shared visited bitset
  and merge state may benefit from interleaving rather than leader-local
  placement.
- Consider a small `default|first-touch|interleave|local` runtime policy only
  after measurements show that more than the current fixed evaluation policy
  is needed.

### 3. Reuse live worker threads across searches

Thread and team allocations persist when the pool configuration is reused, but
the pthreads themselves are still created and joined for each search batch.
Keeping pinned workers alive could reduce startup overhead and make affinity and
memory ownership easier to reason about. This should be attempted only if
profiles show that thread creation is material for the evaluated batch sizes.

### 4. Improve portability where needed

- Add an AVX2 distance path if Swarm must run efficiently on machines without
  AVX-512. The scalar implementation remains the correctness fallback.
- Test affinity failures and restricted CPU masks explicitly, returning a clear
  error rather than relying on the evaluation machine's topology.
- Document the OpenMP affinity settings used by independent beam search. That
  path first-touches its per-worker state in OpenMP workers and therefore
  depends on `OMP_PLACES` and `OMP_PROC_BIND` for deterministic placement.

## Deliberate non-goals

- Do not add aligned or padded vector rows. Vectors remain tightly packed, and
  the distance kernels use unaligned SIMD loads where necessary.
- Do not combine base vectors, queries, and ground truth into one owner.
  Evaluation code owns these as separate objects; the search library borrows
  only the base-vector matrix.
- Do not merge the evaluation loaders into the core search types or otherwise
  make a major code-layout revision.
- Do not add alternate graph layouts until profiling identifies graph layout,
  rather than page placement or memory bandwidth, as the next bottleneck.

## Acceptance criteria for remaining work

- Shared large allocations show the expected cross-node page distribution, and
  worker/team-private state is local when a team is node-local.
- Placement comparisons preserve recall, distance counts, and graph-hop counts
  at fixed search parameters.
- A topology-aware mapping, if added, handles restricted CPU masks and reports
  the effective worker-to-CPU-to-node assignment.
- Any new placement or threading policy is retained only when its improvement
  exceeds run-to-run noise without unacceptable memory overhead.
