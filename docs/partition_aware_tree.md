# Partition-aware GPU global octree

The default GPU builder now reuses the Morton ownership established by particle
redistribution. Its output remains the same globally replicated Cornerstone tree.
CPU construction and the final analytical node mapping are unchanged.

## Refinement

1. After local sorting, gather each rank's minimum and maximum key once.
   Derive half-open ownership intervals and check that nonempty ranks have
   strictly ordered, disjoint key ranges. Equal keys must remain on one rank.
   Empty ranks are supported, including an entirely empty input.
2. On the GPU, locate partition boundaries in the current cornerstone array.
   A boundary exactly on a cell edge does not make that cell shared. Repeated
   boundaries and multiple boundaries inside one leaf are deduplicated.
3. Each GPU searches only its local span of leaf intervals for owned splits.
   Leaves fully contained in its interval need no occupancy reduction.
4. Count shared leaves on each GPU and sum only these counts with `MPI_Allreduce`.
   If there are no shared leaves, skip this reduction.
5. Exchange owned split IDs with `MPI_Allgather` (message sizes) and
   `MPI_Allgatherv` (IDs). Rank zero includes the shared split decisions once.
   Every GPU reconstructs the same decision array and refines identically.

For P ranks, the number R of shared leaves is at most P-1. Rank intervals are
inferred from actual key ownership; they may place boundaries differently in
particle-free gaps than the original splitters, without changing leaf counts.
The existing redistribution uses upper-bound cuts, so treating its raw splitter
keys as half-open boundaries would be incorrect; the inferred intervals avoid
that endpoint ambiguity.

Per round, the occupancy reduction contains R 64-bit values rather than L values
for L leaves. Decision dissemination still exchanges S integer split IDs and P
message sizes, where S is the global number of splits. These are logical payload
counts, not measured network bytes. Preparation, synchronization, host/device
transfers and replicated O(M) topology storage remain. No automatic dense fallback
is used: the chosen algorithm stays fixed for a controlled comparison. Small
trees may be faster with the dense algorithm.

## Select and compare

CMake option `P_SFC_PARTITION_AWARE` defaults to `ON`. Both implementations remain
compiled; the option selects the production default. The GPU API also accepts an
explicit final boolean so tests can compare both within one executable.

```bash
bash scripts/run_all_scale.sh -DP_SFC_PARTITION_AWARE=ON
bash scripts/run_all_scale.sh -DP_SFC_PARTITION_AWARE=OFF
```

Each invocation creates a separate results folder by default. Use the same
matrix, seed and repetition count. Do not append both methods into one timing
CSV: the existing timing schema has no method column. The GPU log prints the
method before timing, and `config.txt` records the build option.

For instrumentation, the same option is accepted by `run_collect_metrics.sh`.
With `P_SFC_COLLECT_METRICS=ON`, an additional
`tree_refinement_gpu_rank<R>.csv` records:

- `run_id`: joins the ordinary tree metrics, including ncrit and maxdepth.
- `method`, `nprocs`, `rank`, `iteration`.
- `leaves` (L), `shared_leaves` (R; blank for dense).
- `reduced_counts`: R for partition-aware, L for dense.
- `split_ids`: global number of IDs disseminated; zero for dense.
- `mpi_seconds`: time in refinement collectives only, including waits.

L, R and split_ids describe the replicated round and must not be summed over
ranks. The existing summary MPI time also includes the initial boundary gather;
per-round times exclude that setup. CSV writing remains outside tree timing.
Metric collection stays guarded by the existing compile-time flag.

## Validation

`p_sfc_partition_refinement_tests` runs on MPI without a GPU. It compares sparse
and dense split decisions at every round and checks final leaves against an
independent recursive reference. Cases cover empty input/ranks, repeated keys,
concentration, cell boundaries, uneven ownership, and all particles on the last
rank, with ncrit 1/4/64 and maximum depth 1/3/20.

`p_sfc_gpu_refinement_tests` runs both actual GPU builders on these inputs and
compares cornerstone boundaries, node keys, child links and level offsets,
plus the recursive reference. `run_tests_gpu.sh` invokes it at each tested rank
count. CTest registers the GPU tests when `P_SFC_TEST_GPU=ON`.

Inside an existing GPU allocation, after compiling with `BUILD_TESTING=ON`:

```bash
srun -n 4 --gpus-per-task=1 ./build/src/p_sfc_gpu_refinement_tests
```

Without CUDA hardware, run the communication tests:

```bash
ctest --test-dir build -R p_sfc_partition_refinement_mpi --output-on-failure
```
