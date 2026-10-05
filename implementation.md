# Swarm implementation

This document describes the current data-loading, memory-placement, and main
`SwarmSearch::search()` paths. A search batch is divided among teams. Each team
processes one query at a time, with multiple workers collaborating on that
query.

## Data ownership and loading

Evaluation-side ownership is kept separate from the core search library:

- `datasets::Matrix` is a move-only owner for one tightly packed float matrix.
  Base vectors and queries are loaded into different `Matrix` instances.
- `datasets::GroundTruth` separately owns the ground-truth neighbor IDs.
- `graphs::Graph` is the move-only owner of the graph's dense fixed-stride
  representation.
- `swarm::Dataset` and `swarm::Graph` are non-owning views used by
  `SwarmSearch`. Their owners must outlive the searcher.

The executables receive the base-vector, query, ground-truth, and graph paths
from the command line. They also receive the source vector type and search
space, so adding a compatible dataset does not require editing a compiled
dataset registry.

Matrix files begin with two 32-bit values containing row count and dimension.
The loader validates the computed file size, allocates the final float matrix
once, and reads it in bounded row blocks with `pread`. Float blocks are read
directly into their final locations. `int8` and `uint8` blocks use one bounded
conversion buffer per loader worker and are converted directly into the final
float allocation. There is no second full-size dataset allocation.

Vectors remain tightly packed with `stride == dimension`. The implementation
does not add aligned or padded rows.

## Dataset and query first touch

`datasets::Matrix::load` uses an OpenMP loader team. Dynamic team sizing is
temporarily disabled, and loader worker `i` pins itself to CPU `i` when pinning
is enabled. A static block schedule gives each worker file regions to read or
convert directly into the final matrix. Those writes are the first touch of the
corresponding anonymous pages, distributing the matrix using the same CPU
numbering convention as the search workers.

Base vectors and queries go through the same loader but remain separate matrix
objects. The automatic loader count is bounded by the available OpenMP
processors, `MAX_CORES`, the number of work blocks, and `CPU_SETSIZE`.

This is first-touch placement, not an explicit `mbind` policy. Its node mapping
therefore follows Linux's mapping of the selected CPUs to NUMA nodes.

## Graph ownership, loading, and first touch

The owning graph stores fixed-stride rows of `[degree, neighbors...]`; the
search-facing graph only borrows that allocation. The unused DEG path has been
removed. Supported input paths are the fixed-degree format plus the HNSW and
Vamana import formats.

Graph loading uses the same configurable worker-count, block-size, and affinity
policy as matrix loading:

- A fixed-degree graph is read with parallel `pread` calls directly into the
  final allocation. The loader workers' writes both populate and first-touch
  their assigned graph blocks.
- HNSW and Vamana need format decoding before their rows can be represented in
  Swarm's fixed-stride layout. Their final dense allocation is first filled in
  parallel by pinned workers, establishing page placement; the format-specific
  decoding then writes into that already-placed allocation.
- Programmatically initialized graphs use the same parallel first-touch helper.

The default graph block size is bounded rather than graph-sized, and loading
does not create a second dense graph representation.

## Thread and team context first touch

`ThreadPool` initializes persistent search state in two pinned pthread phases.
Affinity is placed in the pthread attributes before each initialization thread
starts, so construction occurs on the intended CPU rather than migrating there
after allocation.

1. One short-lived initialization thread is created for every future search
   worker. Global worker `i` runs on CPU `i` and constructs its own
   `ThreadContext`, including its reusable `SearchBeam`. Candidate storage grows
   on demand and is retained by the vector across later queries.
2. One short-lived initialization thread is created for every team. It runs on
   that team's leader CPU, `team_id * workers_per_team`, and constructs the
   `TeamContext` used by the team.

The leader-owned `TeamContext` includes the barrier, `AtomicVisitedBitset`,
adaptive `Leaderboard`, query ID, views of the workers' beams, and reusable
merge workspace. The leaderboard contains one atomic kth-distance slot and one
atomic `ceil(k / workers)`-distance slot per worker. Team zero's leader also
creates the global atomic query counter.
Consequently, a node-local team gets leader-local team state while every
worker's private beam is first-touched on that worker's CPU.

Initialization exceptions are captured and reported after all successfully
created initialization threads have been joined. Contexts are non-copyable and
held by `unique_ptr`, so later vector movement cannot relocate their large
allocations.

## Search-thread launch

The thread and team contexts persist across repeated searches while the pool
configuration is active. The pthreads themselves are currently created and
joined for each search batch.

Search worker `i` is given affinity to CPU `i` in its pthread attributes before
it starts. Workers initially wait at a small startup gate. The gate opens only
after every worker has been created, preventing an early team from entering a
barrier while another member has not been launched. If thread creation fails,
the gate switches to an abort state and all successfully created workers exit
without entering the search barriers.

Teams obtain query IDs from the global atomic counter. Worker zero in each team
acts as leader: it resets the visited set and leaderboard, records the start
time, performs the final merge, stores the result and latency, and assigns the
next query. Workers atomically claim their start nodes before inserting them,
then wait at an initialization barrier. Thus duplicate configured starts are
owned by exactly one worker, and traversal cannot claim another worker's start
before initialization finishes. Team barriers separate initialization,
traversal, merge, and query reassignment.
Different teams process different queries concurrently.

## Visited list

Each team owns one `AtomicVisitedBitset` shared by its workers. It stores one
visited bit per graph node in atomic 64-bit words. To claim a node, a worker
first loads its word and then uses a relaxed compare-and-exchange to set the
node's bit. Exactly one worker succeeds, so only that worker computes the
node's distance and inserts it into its queue. Contention can still occur when
workers update different bits in the same word, but it does not create false
visits or duplicate ownership.

The team leader clears the bitset for each query. This is an
`O(number_of_nodes / 64)` operation and is included in measured query latency.

Visited-list alternatives evaluated were shared atomic `uint16_t`/`uint8_t`
tag arrays and packed atomic bitsets using relaxed `fetch_or`, relaxed CAS, and
sequentially consistent `fetch_or`. The packed relaxed-CAS bitset performed
best and is the shared swarm implementation.

Independent beam search uses a non-atomic `uint8_t` `TagArray`. Its reset
advances an epoch and clears the array only when the tag wraps. One visited list
and one `SearchBeam` are constructed by each OpenMP worker, so those objects are
first-touched in the worker that uses them. Unlike the pthread pool, placement
for this path depends on the OpenMP runtime; `OMP_PLACES` and `OMP_PROC_BIND`
should be set for deterministic affinity.

## Worker queue

Every worker context owns a reusable `SearchBeam`, sorted by increasing
`(distance, node ID)`. Insertion uses `lower_bound` and vector insertion. The
queue itself has no fixed capacity and its constructors do not reserve storage.
Fixed-width search uses an explicitly bounded insertion operation, while
adaptive search inserts without a size limit and bounds the queue by distance.
Storage acquired during a query is retained across later queries.

`SearchBeam` maintains a cursor to the nearest unexpanded candidate.
`get_next_and_mark()` advances that cursor instead of rescanning the beam from
the beginning. If a newly inserted candidate belongs before the cursor, the
cursor moves back so the candidate is not skipped. The queue does not scan for
duplicate IDs because the team's CAS visited list supplies that guarantee.

Earlier queue variants included the original rescanning `Beam`, a cursor beam
that retained duplicate checking, and a batch-insertion queue. The persistent
`SearchBeam` combining cursor expansion with removal of the redundant duplicate
scan performed best and is used by both search paths.

## Graph traversal

At the start of a query, each worker initializes its beam from its assigned
start nodes. With the default `gamma == MAX_FLOAT`, it repeatedly takes the
nearest unexpanded candidate, stops at `beam_width`, and uses bounded insertion
to retain at most `max(k, beam_width)` candidates.

Any finite, nonnegative gamma selects adaptive termination instead. Standalone
beam search continues to use its own kth candidate distance. Swarm search uses
a runtime-selected, compile-time-specialized leaderboard bound. The leaderboard
is a logical `workers * k` table of relaxed atomic floats, with cache-line
separation between worker-owned rows. `OWN_K` reads the worker's kth distance,
`MIN_K` takes the minimum kth distance across workers, `MAX_KW` takes the
maximum worker-local distance at rank `ceil(k / workers)` and caps it by the
requesting worker's kth distance, and `BEST` takes the minimum of the latter
two aggregate bounds. This cap prevents a distant, already-idle worker from
indefinitely relaxing the threshold of a worker that is still making progress.
`BEST` remains the default.

`RANK` evaluates the distributed rank-coverage family. For each distinct local
rank `r = ceil(k / m)`, where `1 <= m <= min(workers, k)`, it selects the
mth-smallest published rank-r value and returns the minimum such bound.
Repeated ranks are skipped because later contributor counts cannot improve the
selection at the same rank. `EXACT` copies the complete logical table and uses
one `nth_element` to select its kth-smallest value. Each thread owns a reusable
`workers * k` float scratch array for these selections.

All aggregate values upper-bound the kth distance in the distinct union of
published worker candidates. Missing ranks are represented by `MAX_FLOAT`, so
a bound does not tighten before it has enough supporting candidates. The shared
visited bitset makes normal discovery unique across worker beams. Work stealing
may copy a candidate between beams, but it only takes candidates outside the
victim's protected top `k`, so the duplicate is not published in the victim's
leaderboard row. Leaderboard loads and stores use relaxed atomics: stale
observations are acceptable, while every slot remains race-free.

At the beginning of an iteration, a worker reads its selected bound and defines
`threshold = (1 + gamma) * d_k`. A current candidate beyond the threshold
terminates the worker. Otherwise the queue is pruned once, while retaining at
least its first `k` candidates, and only neighbors within that iteration's
fixed threshold are inserted. This makes every local order statistic
monotonically nonincreasing. After an iteration that inserts a candidate, the
worker publishes its complete first-k ranked prefix for the next iteration.

When runtime work stealing is enabled, each worker context also owns a beam
mutex, an owner-priority flag, and reusable pending-candidate storage. Beam
owners set the priority flag before taking the mutex. Thieves check that flag,
use `try_lock` only, and check the flag again after locking, so thieves never
queue ahead of an owner. Neighbor distances are computed without holding the
beam mutex and accepted candidates are inserted as one owner-locked batch.

Each team owns a `WorkStealingState` with padded atomic idle flags, mutable beam
views, a coordination mutex, and a termination announcement. An idle worker
polls active victims beginning at the next worker ID and claims the nearest
unexplored candidate outside the victim's top `k`. The victim copy is marked
expanded but not removed. A successful thief clears its idle flag before
leaving the coordinator, inserts an expanded copy into its own beam, and visits
its neighbors using the thief's current threshold. The coordination mutex
serializes stealing workers and makes the all-idle termination snapshot
definitive. Waiting workers call `sched_yield` when no claim is immediately
available. The normal search specialization bypasses this state entirely.

Beam width does not participate in adaptive mode. Because the leaderboard and
thread scratch are allocated when the pool is spawned, changing `k` requires
respawning the swarm threads.

For each neighbor successfully claimed in the shared visited list, the worker
computes its distance before applying the active insertion rule.

With work stealing disabled, workers do not lock their queues or exchange
candidates during traversal; cooperation occurs only through the shared
visited list and relaxed-atomic leaderboard. With stealing enabled, the
owner-priority protocol above protects beam access. Each worker reduces its
queue to `k` candidates before the final team merge.

## Search-parameter optimization

The evaluation executables optimize the parameter associated with the active
termination mode. Standard search retains the integer beam-width optimizer.
Adaptive search uses gamma instead. It evaluates gamma 0 and the user-supplied
initial probe. When the probe is infeasible, it repeatedly doubles gamma,
capped at 1, until it finds a feasible upper bound. This avoids evaluating an
expensive gamma of 1 unless smaller probes cannot meet the target. It then
binary-searches the bracket and evaluates recall at each midpoint. A midpoint
meeting the target becomes the upper bound; otherwise it becomes the lower
bound. Search stops when the interval width is at most `0.001` and returns the
feasible upper bound. If gamma 0 is already feasible it is returned immediately.
If gamma 1 is reached and remains infeasible, the target is reported as
unreachable.

Benchmark CSVs therefore have one mode-specific parameter column:
`beam_width` for standard termination or `gamma` for adaptive termination.
Adaptive swarm result identifiers additionally include the leaderboard mode.

## Merge

After traversal, all workers wait at the team barrier. The leader performs a
k-way merge over the sorted worker beams. A min-heap contains the current
position in each beam; after consuming a candidate, the next candidate from
that beam is pushed. A reusable hash set makes final node IDs unique. The merge
stops after producing `k` unique neighbors. A one-worker team bypasses heap
construction and scans its beam directly.

Heap and deduplication storage are reserved in the leader-first-touched team
workspace and reused across queries.

Alternatives evaluated were a locked shared result beam, leader-side incremental
insertion, and concatenation followed by sort and deduplication. The selected
top-`k` k-way merge avoids processing unused beam tails.

## Distance computations

The command-line `--space` selection becomes `DistanceType::L2` or
`DistanceType::IP`. `SwarmSearch::search` and `search_beam` switch on that value
once, before traversal, and enter a metric-specialized template path. The hot
neighbor loop therefore has no virtual or indirect distance call.

`include/swarm/distances.hpp` provides a small inline typed kernel:

- L2 returns squared Euclidean distance.
- IP returns `1 - dot_product`.
- AVX-512 loads, arithmetic, and reduction are used when AVX-512 is enabled at
  compile time.
- A scalar loop handles the tail and is the full fallback for non-AVX-512
  builds.

The SIMD path uses unaligned loads, matching the tightly packed matrix layout.
A neighbor distance is computed only after a worker wins the visited-list
claim, avoiding duplicate work across the team.

## Current NUMA limitations

NUMA placement was identified as a material bottleneck before the internal
first-touch work. On a dual-socket Intel Xeon Platinum 8268 system, with CPUs
0--23 on node 0 and CPUs 24--47 on node 1, a 48-team, one-worker-per-team,
beam-width-305 run improved from roughly 12.6--12.7k QPS to roughly 19k QPS
under `numactl --interleave=all`. Recall and graph work remained effectively
unchanged, indicating a memory-placement and bandwidth effect.

The implemented policy intentionally follows the evaluation machine's existing
thread-pinning scheme. It assumes CPU IDs `0..N-1` are usable and relies on
their operating-system NUMA mapping. It does not yet inspect restricted CPU
masks, discover node topology, or guarantee that every team stays within one
node. If a team crosses nodes, its leader-first-touched visited and merge state
can be remote for some members.

The base/query matrices and graph are shared read-only during search, so
parallel first touch distributes their pages across loader CPUs. Team state is
leader-local, and worker queues are worker-local. Query pointer arrays, result
containers, and latency containers are supplied by evaluation code and are not
reallocated under the pool's NUMA policy.

For reproducible dual-socket benchmarking, record CPU topology, affinity,
loader thread count, and any external `numactl` policy. The internal placement
should be checked with `/proc/<pid>/numa_maps`, `numastat -p`, or equivalent
counters and compared with `numactl --interleave=all`.
