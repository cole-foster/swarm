# Swarm implementation

This document describes the main `SwarmSearch::search()` path. A search batch is divided among teams, with each team processing one query at a time and multiple workers collaborating on that query.

## Visited list

Each team owns one `AtomicVisitedBitset` shared by its workers. It stores one visited bit per graph node in atomic 64-bit words. To claim a node, a worker first loads its word and then uses a relaxed compare-and-exchange (CAS) to set the node's bit. Exactly one worker succeeds, so only that worker computes the node's distance and inserts it into its queue. Contention can still occur when workers update different bits in the same word, but it does not create false visits or duplicate ownership.

The team leader clears the bitset for each query. This is an `O(number_of_nodes / 64)` operation and is included in the measured query latency.

Visited-list alternatives evaluated were:

- Shared atomic tag arrays with `uint16_t` and `uint8_t` tags. These provide cheap logical resets until the tag wraps, but use one or two bytes per node and perform an atomic exchange for each visit.
- Packed atomic bitsets using relaxed `fetch_or`, relaxed CAS, and sequentially consistent `fetch_or`. The CAS bitset performed best and is now the sole shared visited-list implementation.

Independent beam search uses a non-atomic `uint8_t` `TagArray`. Its reset normally advances an epoch and only clears the array when the tag wraps after 256 epochs. This remains useful when a query has only one worker and therefore needs no atomic synchronization.

## Worker queue

Every worker context owns a reusable `SearchBeam`. The beam is a vector of `Candidate` records sorted by increasing `(distance, node ID)`. Insertion uses `lower_bound` to locate the candidate and vector insertion to maintain the ordering and beam-size limit. Its storage is retained across queries.

`SearchBeam` also maintains a cursor to the nearest unexpanded candidate. `get_next_and_mark()` advances this cursor instead of scanning the beam from the beginning on every graph expansion. If a newly inserted candidate belongs before the cursor, the cursor moves back so that candidate is not skipped. The queue does not scan for duplicate node IDs because the shared CAS visited list supplies that guarantee during traversal.

Queue alternatives evaluated were:

- The original `Beam`, which scans from the beginning for the next unexpanded candidate and performs a linear duplicate check on insertion.
- A cursor beam that retained duplicate checking.
- `SearchBeam`, which combines cursor-based expansion, removal of the redundant duplicate scan, and persistent per-worker allocation.
- A batch queue that collected all neighbors from an expansion and merged them into the beam together.

The persistent `SearchBeam` variant performed best and is used unconditionally
by normal swarm search. The independent OpenMP beam-search path uses the same
queue implementation and keeps one reusable `SearchBeam` per worker.

## Graph traversal

At the start of a query, each worker initializes its beam from its assigned start nodes. It then repeatedly takes the nearest unexpanded candidate, checks the beam-width and optional team-tally termination conditions, and reads that node's adjacency list. For every neighbor successfully claimed in the shared visited list, the worker computes its distance and attempts to insert it into its local beam.

Workers do not lock their queues or exchange candidates during traversal. Cooperation happens through the shared visited list and the optional atomic tally. Each worker reduces its queue to `k` candidates before the final team merge.

## Merge

After traversal, all workers wait at a team barrier. The team leader performs a k-way merge over the already sorted worker beams. A min-heap contains the current position in each beam; after consuming a candidate, the next candidate from that beam is pushed. A reusable hash set ensures that node IDs in the final result are unique. The merge stops as soon as `k` unique neighbors have been produced, so it does not process the unused tails of large beams.

For a one-worker team, the implementation bypasses heap construction and scans that worker's sorted beam directly. Heap and deduplication storage are held in a reusable per-team workspace.

Merge alternatives evaluated were:

- Locking a shared result beam while each worker inserted its candidates.
- Having the leader incrementally insert every worker candidate into one result beam.
- Concatenating all worker beams, sorting the combined candidates, and deduplicating them.
- The selected top-`k` k-way merge.

## Multithreading

`spawn_threads(workers_per_team, number_of_teams)` constructs the team and worker state. Each team has a query ID, barrier, shared visited bitset, termination tally, views of its worker beams, and merge workspace. Worker contexts and their queue allocations persist across queries and across repeated `search()` calls while that configuration remains active.

For each search batch, pthread workers are launched and teams obtain query IDs from a global atomic counter. Within a team, worker zero acts as the leader: it resets per-query state, records the start time, performs the final merge, stores the result and latency, and assigns the next query. Team barriers separate initialization, traversal, merge, and query reassignment. Different teams process different queries concurrently.

The implementation does not currently perform explicit NUMA-aware allocation. Memory placement is inherited from the operating system's first-touch policy; the consequences and possible improvements are described below.

## NUMA placement

NUMA placement has a large effect on throughput. On a dual-socket Intel Xeon Platinum 8268 system, with CPUs 0--23 on NUMA node 0 and CPUs 24--47 on NUMA node 1, a fixed `workers_per_team=1`, `num_teams=48`, `beam_width=305` test improved from approximately 12.6--12.7k QPS to approximately 19k QPS when run with `numactl --interleave=all`. Recall, beam width, distance computations, and graph hops remained effectively unchanged, indicating that the difference came from memory placement and available memory bandwidth rather than from the search algorithm or queue/merge policies.

The likely cause is Linux first-touch allocation. The dataset, graph, and per-team visited bitsets can be initialized or first cleared by a launcher thread before the search workers run. Their pages may therefore be concentrated on one socket even though workers execute on both sockets. Swarm search generates substantial memory traffic: for a 10-million-node graph, each atomic visited bitset is about 1.25 MB and is cleared once per query, in addition to random graph accesses and vector reads for distance computations. Interleaving spreads these pages across both NUMA nodes and lets the workload use both memory controllers, reducing remote-access contention and slow-team stragglers.

For reproducible dual-socket benchmarking, `numactl --interleave=all` is a useful baseline and the NUMA policy, CPU topology, and thread placement should be recorded with results. Worker IDs are currently assigned to consecutive CPU IDs, so team boundaries should also be checked against socket boundaries; a team spanning sockets shares its atomic visited bitset across those sockets.

A future NUMA-aware implementation could improve on whole-process interleaving by:

- interleaving the shared, read-only graph and vector data across sockets;
- allocating and first-touching each team's visited bitset on the team's socket when all of its workers are socket-local;
- allocating each reusable worker queue on the worker that owns it;
- assigning complete teams to one socket where practical, and deliberately interleaving shared team state when a team must span sockets.

These policies should be compared against `--interleave=all`, since the best placement may depend on dataset size, workers per query, number of concurrent teams, and whether a team crosses a NUMA boundary.

## Distance computations

`Dataset` is a non-owning view over the contiguous vector data. At construction, it selects either L2 squared distance or inner product and stores the corresponding function pointer and dimension parameter. The distance implementation can select an available SIMD specialization based on the vector dimension and build target.

During swarm traversal, distance is computed only after a worker successfully claims a neighbor in the CAS visited list. This prevents redundant distance computations for graph neighbors shared among workers. Start-node distances are computed during each worker's beam initialization. Optional compile-time metrics count distance computations and graph hops without changing the queue or merge algorithm.
