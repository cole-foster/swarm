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

The persistent `SearchBeam` variant performed best and is used unconditionally by normal swarm search.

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

The implementation does not currently perform explicit NUMA-aware allocation. Graph and vector data are shared read-only, while team state may be accessed across NUMA nodes depending on thread placement.

## Distance computations

`Dataset` is a non-owning view over the contiguous vector data. At construction, it selects either L2 squared distance or inner product and stores the corresponding function pointer and dimension parameter. The distance implementation can select an available SIMD specialization based on the vector dimension and build target.

During swarm traversal, distance is computed only after a worker successfully claims a neighbor in the CAS visited list. This prevents redundant distance computations for graph neighbors shared among workers. Start-node distances are computed during each worker's beam initialization. Optional compile-time metrics count distance computations and graph hops without changing the queue or merge algorithm.
