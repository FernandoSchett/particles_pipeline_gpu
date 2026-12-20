# Tree correctness tests

## Run locally

After configuring and building with `BUILD_TESTING=ON` (the default):

```bash
ctest --test-dir build --output-on-failure
```

This runs the C++ tests, 14 Python validator tests, and CPU end-to-end tests
with 1, 2, and 4 MPI ranks. Each end-to-end test uses five generated PEPC
fixtures and the bundled 10,000-particle snapshot.

Additional four-rank tests exercise `(ncrit, maxdepth)` values `(64,3)`,
`(1,1)`, `(2,20)` and `(64,15)`. The same tests are registered for GPU when
`P_SFC_TEST_GPU=ON`. Both implementations now default to `ncrit=1`, `maxdepth=15`.

Enable GPU end-to-end tests on a machine with working CUDA and CUDA-aware MPI:

```bash
cmake -S . -B build -DP_SFC_TEST_GPU=ON
cmake --build build
ctest --test-dir build -R p_sfc_gpu_tree_reference --output-on-failure
```

These tests use 1, 2, and 4 ranks. To run only one GPU rank:

```bash
python3 py_apps/run_tree_correctness.py --device gpu \
  --executable build/src/gpu_mpi_p_sfc_exe --ranks 1
```

The runner uses temporary output directories. Add `--output-dir results/tests/edge_cases`
to retain fixtures and generated files in a unique subdirectory.

The Python runner retains `--ncrit 64 --maxdepth 10` to select another combination;
it passes these values positionally to the C++/CUDA binaries.
For existing CPU `.tree` files, pass matching `--ncrit 64 --max-depth 10` to
`verify_tree_file.py`: this legacy file format does not store those parameters.
GPU `.gtree` files already store both parameters and the validator reads them.

## Checks

- **Particle/tree consistency:** recompute Morton keys from input coordinates;
  check node intervals, counts, leaf ranges, and refinement against Python references.
- **Conservation:** compare coordinate multisets before and after MPI redistribution,
  including multiplicities. Equal total counts alone cannot pass this check.
- **Distributed CPU tree:** check quantile ownership, branch ranges, global skeleton,
  and remote stubs against the corresponding branch on its owner rank.
- **Distributed GPU tree:** compare cornerstone boundaries, node keys, child offsets,
  and level offsets exactly between ranks when `P_SFC_VERIFY_REPLICAS=1`.
  The runner enables this check during export, outside timed tree construction.
- **Independent references:** `tree_reference.py` builds a simple recursive sparse
  hashed tree and a full-child cornerstone tree. Their stopping rules differ,
  so CPU and GPU node lists are not expected to match each other.
- **Edge cases:** one particle with empty ranks, 129 coincident particles, mixed
  duplicate keys, concentrated particles, domain boundaries and adjacent floats.
- **Validator regression tests:** deliberately corrupt counts, ownership, ranges,
  keys, flags, topology, and binary files and require rejection.

## Validate existing files

```bash
python3 py_apps/verify_tree_file.py output.tree --particles output.par \
  --input-pepc input.mpi
python3 py_apps/verify_global_tree_file.py output.gtree --particles output.par \
  --input-pepc input.mpi
```

Alternatively, `--before-par before.par` checks conservation of coordinates and
keys against a particle dump taken before redistribution. Without `--particles`,
the validators perform structural checks only.

The PEPC reader/fixtures assume the project's current binary layout: 128-byte
header and 216-byte records. Particle dumps discard PEPC particle labels;
conservation therefore checks observable coordinates and their multiplicities,
not identity between otherwise identical particles. Empty ranks are exercised
end to end; a globally empty input is covered only by the Python reference tests.

## Slurm

`bash scripts/run_all_tests.sh` checks the normal snapshot runs against
their particle files and PEPC input, and runs the edge cases with up to four
ranks per device. Set `RUN_EDGE_CASES=0` to skip that additional fixture suite.
GPU runs enable the replica check. Artifacts stay under `results/tests/` or
`P_SFC_OUTPUT_DIR`.
Set `NCRIT` and `MAXDEPTH` to apply the same settings to the cluster binaries,
edge-case runner, and CPU reference validator.

## Joint CPU/GPU prefix-histogram validation

`p_sfc_cpu_gpu_validation` implements the host/device comparison in **one MPI
execution**. It is a separate test executable (requires `BUILD_TESTING=ON` and
`P_SFC_BUILD_GPU=ON`); benchmark algorithms and their timings are unchanged.

Each rank:

1. Reads/generates particles on the host once and copies that array to its GPU.
2. Generates keys, discovers splitters, redistributes and sorts on CPU and GPU
   using the existing production functions. Checks initial keys, splitters,
   sorted order, and the complete local particle multisets (keys + coordinates).
   Equal-key tie ordering is ignored. Comparing each rank checks ownership too.
3. Counts host keys by prefix of length `3 * VALIDATION_DEPTH` bits.
4. Builds the GPU cornerstone/tree with the selected `ncrit` and `maxdepth`.
5. Copies cornerstone, node keys, child offsets and level offsets to the host.
   Leaf occupancies are calculated on the GPU from its local sorted particles
   and actual cornerstone boundaries, then copied too. The production topology
   does not store particle counts, so these counts accompany its arrays.
6. Traverses actual child links from the root, sums descendant leaf occupancies
   into bins at the selected level, and compares them exactly with the host-key
   histogram. This path does not use host particle keys to construct its bins.
7. Writes per-rank CSVs and reduces both histograms to rank zero for a global
   comparison/CSV. The Slurm runner plots both curves and their difference.

`VALIDATION_DEPTH` defaults to **1**, accepts **0..6**, and must not exceed
`maxdepth`. Its limit bounds the dense histogram to at most 262,144 bins.
An occupied adaptive leaf above the chosen validation level causes **FAIL**:
its finer distribution cannot be recovered from the tree alone. Choose a
shallower validation level or a smaller `ncrit`. Empty coarse leaves contribute
zero. The validator never silently fills missing bins from host particles or
changes the tree refinement rule. For a single-particle root leaf, use level 0.

### Cluster

From the project root, run the full suite (including rebuild):

```bash
VALIDATION_DEPTH=1 NCRIT=1 MAXDEPTH=15 GPU_MAX_NP=4 CPU_MAX_NP=4 \
  bash scripts/run_all_tests.sh
```

With binaries already rebuilt, run only the GPU allocation/tests, which now
also execute the joint test for each selected MPI size:

```bash
VALIDATION_DEPTH=1 GPU_MAX_NP=4 bash scripts/run_tests/call_tests_gpu.sh
```

CSVs and PNGs are saved under `results/tests/prefix_validation/n<RANKS>/`
(or the corresponding `P_SFC_OUTPUT_DIR`). Filenames record the rank count,
`ncrit`, `maxdepth`, validation level, and local rank/global scope. Repeated
runs of the same configuration overwrite those files.

The test can also run directly inside an active GPU allocation:

```bash
VALIDATION_DEPTH=1 P_SFC_OUTPUT_DIR=results/tests/prefix_validation \
  srun -n 4 --gpus-per-task=1 ./build/src/p_sfc_cpu_gpu_validation \
  pepc_shape 3 67 strong table - 1 15
python3 py_apps/plot_prefix_histograms.py results/tests/prefix_validation/prefix_*.csv
```

CTest registers `p_sfc_cpu_gpu_prefix_mpi_1`, `_2`, `_4` when
`P_SFC_TEST_GPU=ON`. `p_sfc_prefix_histogram` tests host traversal without CUDA:
known counts, adaptive depths, empty ranks, shallow occupied leaves, corrupted
links/keys/intervals, and a count mismatch that preserves the total.

## Validation versus benchmark timing

Internal CPU correctness checks are controlled at compile time by
`P_SFC_ENABLE_VALIDATION` (default `ON`). `run_all_tests.sh` builds with
`-DP_SFC_ENABLE_VALIDATION=ON -DBUILD_TESTING=ON`; `run_all_scale.sh` builds with
both flags `OFF`. `#ifdef` removes optional scans and validation collectives
from the benchmark call path, including their runtime activation conditions.
Direct test runners use the existing binary: rebuild with validation `ON`
after a benchmark build. Required algorithm operations, MPI/CUDA synchronization
and error checks remain. CPU/GPU particle and tree files are exported only for
power < 4, after timing. GPU tree summary printing also occurs after timing.

## Partition-aware versus dense GPU refinement

The GPU test pipeline also runs `p_sfc_gpu_refinement_tests` at each selected
rank count. It compares the complete output arrays of both algorithms and an
independent recursive leaf reference on adversarial inputs. Host-only MPI tests
exercise the sparse communication separately. See
[partition-aware tree validation](partition_aware_tree.md#validation).

## Validation figures on JURECA

Run `bash scripts/run_all_tests.sh` from the project root. Alongside the PEPC
tests, the GPU allocation runs the joint CPU/GPU validator on box, triangle
and torus, using seed 67 and 10,000 particles per geometry in strong mode.
`FIGURE_POWER` accepts 3, 4 or 5. `FIGURE_RANKS` defaults to `GPU_MAX_NP`
(8 by default). One rank uses one GPU. The global MPI rank identifies each
GPU across nodes. The existing PEPC dump setting `PP` is independent.

Each run creates `results/tests/validation/n<R>_pp<P>_<suffix>/` under the
default test output root. After releasing the GPU allocation, the launcher
writes `load_balance` and `ownership_{box,triangle,torus}` in PNG and PDF.
The bars compare actual initial and redistributed counts with the ideal
mean. The scatter plots include every redistributed particle. The CSV
`load_balance.csv` contains all bar values. Each geometry directory holds
per-rank coordinates, counts and the local and global prefix CSVs and PNGs.

The joint validator compares sorted particle data and histogram bins on
each rank and across ranks. `VALIDATION_DEPTH` defaults to 1 (eight bins).
Choose a level no deeper than the shallowest occupied leaf. An occupied
leaf cannot be assigned to finer bins using only its particle count.
These small runs demonstrate correctness independently of performance runs.

## PEPC dataset demonstration

The input is a single complete restart, not a directory of MPI rank shards.
Check the header count and expected byte length before requesting GPU time.

```bash
python3 py_apps/pepc_depth.py --inspect /p/scratch/pepcexa/chew1/particles_1e8
```

If multiple snapshots match, choose the timestep used by the original PEPC CPU
run. Check the input provenance, domain convention, threshold and depth with
the original run. A matching record size alone cannot verify these details.

Use an existing parallel profiling campaign's frozen executable. This new
run allocates 16 GPUs (four nodes at four GPUs/node), with ncrit 1 and
depth limit 20 by default. Set PEPC_RANKS, NCRIT or MAXDEPTH if needed.
The power argument 4 disables large particle and tree dumps. Particle count
comes from the file. Outputs go to a new results/pepc/run_XXXXXX directory.

```bash
bash scripts/run_pepc_depth.sh /path/to/restart.mpi results/metrics/run_XXXXXX
```

Refinement starts at the root with fixed particle positions. Every split
creates eight children. A terminal leaf never becomes overloaded later.
Consequently the number of splits in round d equals the global internal
node count at depth d. Read rank zero once because the GPU topology is
replicated. The tool verifies convergence and final node and leaf totals.
Depth 20 allows internal nodes at 0–19 and leaves down to 20.
The count CSV includes the terminal level with zero internal nodes.

To compare with the original PEPC CPU implementation, supply its global
unique internal-node counts with CSV header `depth,internal_nodes`, one
row per depth starting at zero. Exclude leaves and duplicate remote nodes.
The program cannot determine whether the two inputs or domains match.
Keep the comparison separate from the standalone GPU plot.

```bash
python3 py_apps/pepc_depth.py --metrics results/pepc/run_XXXXXX \
  --reference pepc_cpu.csv --output results/pepc/run_XXXXXX/comparison
```

For a small existing GPU test dump, use `--gtree path/to/file.gtree` instead
of `--metrics`. The dump validator reads the full tree into host memory.
Do not use that path on large production data.
