# Data, memory-placement, and distance-computation improvement plan

## Goals

This work should make the `swarm` executables independent of the hard-coded dataset registry, give every large allocation one clear owner, improve SIMD data access, and make two-node NUMA placement deliberate and reproducible. Each optimization should be introduced separately so its throughput benefit and memory cost can be measured.

The target invariants are:

- The executable is configured by file paths, file formats, and a distance metric. A dataset name is only an optional label for result files.
- Base vectors, queries, ground truth, and the graph each have exactly one owning in-memory representation. Search objects use non-owning views or references to those owners.
- Loading never creates a second full-size copy of the dataset. Format conversion or row padding may use only fixed-size staging buffers.
- The logical vector dimension is distinct from the physical row stride.
- Shared read-only data can use the bandwidth of both NUMA nodes, while thread- or team-private state is allocated on the node that uses it.
- A distance computation is a small inline operation in the graph-search loop, with no virtual call or indirect function-pointer call.

## Findings from the current code

### Loading and ownership

`scripts/main-run-swarm.cpp` and `scripts/main-run-beam.cpp` already accept paths for the base vectors, queries, ground truth, and graph. However, they also require `--dataset_name`, and `include/datasets.hpp` uses that name to hard-code the vector count, dimension, input type, and metric. Consequently, adding a dataset requires editing and rebuilding C++ code even though the binary files contain their row and dimension metadata.

There are two layers for both vectors and graphs:

- `datasets::Dataset<float>` owns the loaded base/query arrays and ground truth, while `swarm::Dataset` borrows its base pointer.
- `graphs::Graph` owns the loaded graph, while `swarm::Graph` borrows its graph pointer.

The borrowing constructors currently do not copy the large arrays, so there is not a second full dataset or graph allocation at this boundary. The problem is duplicated abstractions and fragile lifetime management, not an active `memcpy` there. The old owning-copy code remains commented out, some tests still describe the constructor as copying, and the raw-pointer owner types are copyable, making future ownership mistakes easy.

The loaders allocate with `new[]`. `fbin` is read directly into its final float array. `i8bin` uses a bounded chunk and converts it into the final float array; `u8bin` uses a one-row temporary. Thus byte-to-float conversion does not currently create a second full float dataset, but allocation, alignment, validation, and conversion behavior are inconsistent. Ground-truth IDs and distances are both retained even though recall evaluation only uses the IDs.

### Alignment and graph layout

The current vector layout is tightly packed with a stride equal to the dimension. Aligning only the start of this allocation would not align every vector. For example, a 100-float vector occupies 400 bytes, so successive vectors start at different offsets within a 64-byte cache line.

`AVS-main/src/util.cpp::load_data_aligned()` solves this by rounding each row to the SIMD width, zero-filling its tail, and retaining both `dimension` and `vector_shift`. `ParlayANN/algorithms/utils/point_range.h` similarly rounds each point's byte stride to 64 bytes, uses a large aligned allocation, requests transparent huge pages, and copies file blocks into the final array in parallel. For Swarm's current float datasets, rounding to 16-float rows has the following memory cost:

| Dimension | Padded stride | Extra vector storage |
| ---: | ---: | ---: |
| 96 | 96 | 0% |
| 100 | 112 | 12% |
| 128 | 128 | 0% |
| 200 | 208 | 4% |
| 768 | 768 | 0% |
| 1280 | 1280 | 0% |
| 1536 | 1536 | 0% |

That 12% is about 480 MB at 10 million 100-dimensional float vectors, so padded storage should be benchmarked rather than assumed to be an unconditional win. Modern x86 unaligned loads are often inexpensive, while a larger random-access working set can be expensive.

The current graph layout is a dense fixed-stride array with rows of `[degree, neighbor 0, ...]`. For degree 64, a row is 65 integers or 260 bytes, so merely aligning the allocation does not align subsequent adjacency lists. Neighbor IDs are scalar data, not SIMD operands, so AVS-style vector alignment does not directly apply. Plausible improvements are better cache-line row placement, huge-page/TLB behavior, or a smaller graph representation; each has a different tradeoff and needs its own measurement.

### NUMA placement

Large vector and graph arrays are allocated and populated by the launcher thread. Under Linux first-touch placement, this can put almost all pages on one socket. Per-team visited structures are also constructed by the launcher rather than by the workers that use them. Pthread workers are pinned by treating their sequential worker ID as a CPU ID, which happens to match the observed 48-core machine (`0-23` on node 0 and `24-47` on node 1) but is not safe under a restricted CPU set or a different topology.

The existing measurement in `implementation.md` is strong evidence that memory bandwidth is limiting performance: the documented 48-thread test improves from about 12.6--12.7k QPS to about 19k QPS with `numactl --interleave=all`, without meaningful changes in recall or search work. `numactl --interleave=all` should therefore remain the reference policy while an in-process implementation is developed.

### Distance computation

`include/swarm/distances.hpp` contains roughly the full HNSW space/interface machinery and many inactive SIMD variants. The constructors currently select only the newer L2 or inner-product functions, but `swarm::Dataset` stores the result as a function pointer with `void*` arguments. Every hot distance call passes through `SwarmSearch -> Dataset -> indirect function`, preventing the desired cross-call inlining. `distances-new.hpp` already contains the intended smaller shape but is not wired into the search path.

The active definitions use squared L2 and `1 - dot product`; those semantics must remain unchanged. Cosine search should continue to be represented as inner product over vectors normalized before loading or preprocessing.

## Target design

### 1. Replace the dataset registry with generic, owning storage

Introduce one move-only `VectorMatrix<float>`-style type with:

- an RAII allocation;
- `rows`, `dimension`, and `stride` metadata;
- indexed access as `data + row * stride`;
- an explicit alignment guarantee;
- no copy constructor or copy assignment; and
- a cheap, explicit non-owning view if one is needed by search code.

Use the same representation for base vectors and queries. Make the search-facing `Dataset` own the base matrix, or construct it from an owner whose lifetime is visibly outside `SwarmSearch`; do not keep both `datasets::Dataset` and `swarm::Dataset`. Ground truth should be a separate evaluation type backed by one flat `std::vector<index_t>` with `(query, rank)` indexing. Skip ground-truth distances during loading unless a later feature explicitly requests them.

The command-line interface should require semantic input rather than a registered dataset:

```text
--data PATH
--queries PATH
--ground-truth PATH
--graph PATH
--data-type float|int8|uint8
--distance l2|ip
--graph-format vamana|hnsw|fixed|deg
--dataset-label NAME        # optional; output naming only
```

The current short/long path flags can remain as compatibility aliases for one release. `--dataset_name` must stop selecting dimensions or distance behavior. `run-swarm.sh` and `run-beam.sh` may keep their dataset `case` statements as convenient experiment presets, just as `ParlayANN/swarm/run-parlay.sh` does, but the compiled executable must work with arbitrary compatible paths.

The binary loader should:

1. Open in binary mode and read the two 32-bit header fields.
2. Infer row count and dimension from the file, compute byte counts with overflow checks, and validate the exact file size.
3. Allocate the final destination once.
4. For packed float input with no row padding, read or `pread` directly into that destination.
5. For byte conversion or padded rows, use fixed-size per-loader-worker staging blocks and copy/convert directly into the final destination. Peak memory should be `final storage + O(worker count * block size)`, never another `O(rows * dimension)` allocation.
6. Zero any padded elements so L2 and inner product can safely process a padded stride if that variant wins the benchmark.
7. Report actionable short-read, malformed-header, dimension-mismatch, and allocation errors without `exit()` or `abort()` inside library code.

Literally zero temporary bytes is incompatible with simultaneously converting packed byte input or reshaping packed rows into a padded layout. The meaningful requirement is no second full-size dataset. If true zero-copy startup is later required, add an offline converter to a versioned, padded on-disk format and memory-map that format; do not complicate the first implementation with this path.

After loading, validate once that:

- base and query dimensions match;
- graph vertex count equals the base row count;
- ground truth covers the selected queries and contains at least `k` IDs; and
- all sizes fit the `index_t` and address-space limits.

### 2. Add alignment as a measured storage policy

Create a reusable aligned buffer using RAII and a matching deallocator. Guarantee at least 64-byte alignment. Keep allocation alignment independent from row stride so these layouts can be compared:

- **Tight:** 64-byte-aligned allocation, `stride == dimension`, unaligned SIMD loads for arbitrary rows.
- **Padded:** 64-byte-aligned allocation, `stride == round_up(dimension, 16)`, every row aligned and its tail zeroed.
- **Padded-stride computation:** same padded storage, but compute over `stride` instead of `dimension` to remove the scalar tail. Zero padding preserves both squared-L2 and inner-product results.

Select one default only after measuring load time, resident memory, distance-kernel throughput, end-to-end QPS, and tail latency. Test at least dimensions 96, 100, 200, and 768 so the result is not biased toward dimensions that already align naturally.

Transparent huge pages should be another independent switch. For sufficiently large buffers, page-align the advised range and call `madvise(..., MADV_HUGEPAGE)`; retain it only if page-fault time, TLB counters, and QPS improve. SIMD alignment itself needs 64 bytes, not a 2 MiB allocation boundary.

For the graph, prototype these layouts behind the same `Graph` API:

- **Current AoS baseline:** `[degree, neighbors...]` fixed-stride rows.
- **Aligned SoA:** one degree array and one 64-byte-aligned neighbor matrix. Round `neighbor_stride` to 16 IDs only as an experimental option. Degree-64 neighbor rows are then exactly 256 bytes without padding the degree into every row.
- **Compact CSR:** offsets plus a packed neighbor array, avoiding unused fixed-degree slots at the cost of another offset access.

Compare bytes per vertex, LLC/TLB misses, graph load time, and search QPS. Do not pad the existing 65-integer degree-64 row directly to 80 integers by default: that adds about 23% graph storage without providing SIMD work. Preserve the layout with the best end-to-end result, not necessarily the most aligned one.

### 3. Implement an explicit two-node NUMA policy

Add a small topology/placement layer and a CLI option such as:

```text
--numa-policy default|interleave|local
```

`default` leaves placement to the operating system, `interleave` targets shared arrays across the two allowed NUMA nodes, and `local` is for controlled single-node runs. Initially, supporting exactly two nodes is sufficient, but discover them from the process's allowed CPU mask and sysfs/libnuma rather than hard-coding CPU 24 as the boundary.

Use the following placement policy:

- **Base vectors, graph, and queries:** interleave page-aligned stripes across node 0 and node 1 because searches on both sockets read random portions of these shared arrays. Parallel loader workers should be pinned before they write their assigned stripes, making population itself the first touch. Use `pread` or independent file regions so loading can proceed in parallel without a shared stream position.
- **Visited state, worker queues, merge workspaces, and other mutable search state:** assign complete teams to a socket where possible, then allocate or first-touch each object on that socket. If a team must cross sockets, explicitly interleave its shared visited state and record that fact.
- **Thread placement:** enumerate allowed physical CPUs by NUMA node, place a team's workers on the same node where possible, and expose/log the final worker-to-CPU-to-node map. Avoid crossing sockets within a team until each node lacks enough available CPUs.

Interleave at page or huge-page-sized stripes, not at vector boundaries. The two nodes should touch alternating stripes of the final allocation. This balances memory-controller traffic while retaining only one dataset and one graph. Parallel first touch should be part of the loader, not a later read-only scan: a read does not necessarily establish placement for already-populated anonymous pages.

Keep `numactl --interleave=all` as the correctness/performance baseline. Validate the in-process policy with `/proc/self/numa_maps`, `numastat -p`, or equivalent counters in a diagnostic mode. The in-process result should have an approximately balanced page distribution for shared arrays and should match or outperform the external interleave baseline before it becomes the default.

This phase should also move long-lived worker creation earlier. Workers should pin themselves and first-touch their reusable private state once, then remain available across repeated evaluations where practical. At minimum, provide an initialization task executed by each pinned worker so allocations made by the launcher are not all placed on the launcher's node.

### 4. Replace the HNSW distance framework with inline kernels

Reduce `include/swarm/distances.hpp` to small typed kernels modeled on `AVS-main/include/distance.h`:

```cpp
template <DistanceType Metric>
SWARM_ALWAYS_INLINE float distance(const float* a, const float* b,
                                   std::size_t dimension);
```

Provide squared L2 and `1 - inner_product`. Use typed `const float*` and an integer dimension/stride rather than `void*` parameters. Keep an AVX-512 implementation with FMA and reduction for the current target, plus a correct scalar fallback; evaluate an AVX2 implementation if binaries need to perform well on machines without AVX-512. Loads should match the selected storage policy (`loadu` for tight rows, aligned loads only when the row-alignment invariant is guaranteed).

Inlining requires more than adding the `inline` keyword. Dispatch on the runtime metric once outside the hot traversal:

```text
search(metric)
  -> search_impl<DistanceType::L2>(...)
  -> search_impl<DistanceType::IP>(...)
```

Template or otherwise specialize the traversal path so the metric is known at compilation and the kernel body can be inserted into the neighbor loop. Remove `SpaceInterface`, `DISTFUNC`, runtime CPU probing that is unused under the current `-march=native` build, and the duplicate `distances-new.hpp` after migration. Keep `Dataset` responsible for pointer/stride access, not indirect distance dispatch.

Confirm the result in generated assembly: the neighbor loop should contain SIMD arithmetic and no indirect call to a distance function. Because FMA and SIMD reductions can change floating-point summation order, compare against a scalar reference with a scale-aware tolerance and verify end-to-end recall rather than requiring bitwise-identical distances.

## Implementation sequence

### Phase 0: freeze baselines

- Record the compiler, flags, CPU topology, kernel NUMA policy, dataset/graph sizes, and current Git commit.
- Save load time, peak RSS, QPS, p50/p95/p99 latency, recall, distance count, and hop count for fixed beam widths.
- Run at least a single-node configuration and the documented 48-thread dual-node configurations under both node-0 binding and `numactl --interleave=all`.
- Add a small standalone distance microbenchmark for representative dimensions and both metrics.

### Phase 1: generic loader and single ownership

- Add the aligned-buffer/vector-matrix owner and a flat ground-truth owner.
- Move format parsing/loading into the `swarm` library and make it independent of dataset names.
- Migrate both executables to explicit data type, distance, graph format, and paths.
- Merge the owning and borrowing dataset/graph layers; make all large owners move-only.
- Remove executable dependencies on `include/datasets.hpp` and `include/graphs.hpp`, then delete the obsolete headers after all tests and utilities migrate.
- Measure peak RSS to prove that no full-size duplicate exists.

### Phase 2: simplify and inline distances

- Replace the HNSW-derived interface with typed L2/IP kernels.
- Specialize the hot search traversal once per metric.
- Add scalar-reference correctness tests, inspect assembly, and run the distance microbenchmark.
- Re-run end-to-end recall and fixed-work performance before changing layout or NUMA placement.

### Phase 3: vector-layout experiments

- Add tight versus padded stride as an internal/benchmark option.
- Test logical-dimension versus padded-stride distance loops.
- Test transparent huge-page advice independently.
- Choose and document the default from end-to-end results; keep a non-default layout only if it is useful for a known dataset class.

### Phase 4: NUMA-aware population and thread-local state

- Discover allowed CPUs and the two-node topology.
- Add pinned parallel population/first-touch for vectors and graphs.
- Make team assignment socket-local and first-touch team/worker state on its assigned socket.
- Add placement diagnostics and compare with external `numactl` baselines.
- Update run scripts to select and log NUMA policy explicitly instead of silently relying on the launch environment.

### Phase 5: graph-layout experiments

- Implement aligned SoA and compact CSR prototypes behind the existing neighbor-access API.
- Load directly into the candidate final representation without constructing a second full graph.
- Compare memory use and fixed-work search performance on multiple degrees and datasets.
- Retain one production layout and remove experimental branches that do not win.

## Tests and acceptance criteria

### Unit and integration tests

- Load small generated float, signed-byte, and unsigned-byte files and verify headers, conversions, row stride, alignment, zero padding, and exact values.
- Reject truncated files, trailing bytes, zero sizes, arithmetic overflow, incompatible query dimensions, graph/data count mismatches, and insufficient ground truth.
- Verify move-only ownership and destruction with sanitizers; update the current dataset test whose name incorrectly says the borrowing constructor copies data.
- Compare L2 and IP kernels with a double-precision or scalar reference for dimensions around SIMD boundaries (`1, 3, 15, 16, 17, 96, 100, 200, 768, 1280`).
- Exercise both metrics through the full search dispatch and verify recall on a deterministic small graph.
- Check all graph layouts return identical degree/neighbor sequences.
- Add a loader memory test or benchmark that records peak RSS; the allowance above final resident storage must be bounded by configured staging buffers, not scale as another dataset.

### Performance decision rules

- Use fixed beam widths when comparing low-level changes so every run performs equivalent graph work. Confirm recall, average distances, and hops remain stable.
- Run multiple repetitions and report medians plus variability. Do not select a layout based on a single QPS result.
- Treat load time, peak RSS, and memory overhead as first-class metrics alongside QPS and latency.
- Use hardware counters where available: cycles, instructions, LLC misses, dTLB misses, memory bandwidth, and local versus remote NUMA accesses.
- Promote an optimization to the default only when its improvement exceeds run-to-run noise on the workloads it targets and it has an acceptable memory cost. Keep the original/reference policy available until the new result is reproduced.

## Expected file-level changes

- `include/swarm/dataset.hpp`, `src/dataset.cpp`: single owning/view model, dimension/stride access, no distance function pointer.
- New `include/swarm/storage.hpp` and `src/storage.cpp` (names may be adjusted): move-only aligned allocation, vector/query/ground-truth loaders, bounded parallel population, and placement policy hooks.
- `include/swarm/graph.hpp`, `src/graph.cpp`: owning graph storage and swappable AoS/SoA/CSR neighbor layouts.
- `include/swarm/distances.hpp`: concise typed inline L2/IP kernels; remove `distances-new.hpp` after migration.
- `include/swarm/swarm-search.hpp` and search implementation files: one-time metric dispatch and templated hot traversal.
- `scripts/main-run-swarm.cpp`, `scripts/main-run-beam.cpp`: generic CLI and unified validation; remove `datasets::Dataset`/`graphs::Graph` adapters.
- `scripts/run-swarm.sh`, `scripts/run-beam.sh`: remain optional named presets, pass explicit type/metric/format, and record NUMA policy.
- `CMakeLists.txt`: optional NUMA dependency/feature detection and explicit ISA build options if portability beyond `-march=native` is needed.
- `tests/`: loader-format, ownership, alignment/stride, malformed-input, NUMA-policy, distance-reference, and graph-layout tests plus focused microbenchmarks.
- Remove `include/datasets.hpp`, `include/datasets-1.hpp`, and `include/graphs.hpp` once their useful evaluation and format code has moved under the `swarm` namespace.

## Recommended first milestone

Complete Phases 0--2 before attempting graph-layout changes. That milestone removes hard-coded dataset knowledge, establishes single ownership with bounded loading memory, and places a genuinely inline distance kernel in the search loop while preserving the current tight layout and external NUMA policy. It provides a clean, measured baseline from which alignment, huge pages, first-touch policy, and graph representation can each be evaluated independently.
