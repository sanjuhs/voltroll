# Eight SKY130A Newton systems in one cuDSS batch

This standalone experiment measures the numerical work of solving **eight real linear systems** extracted from independent ngspice 47 transients. It compares a single CPU thread using KLU, eight sequential GPU solves using cuDSS and one grouped cuDSS solve with eight distinct matrices. The eight systems share a sparsity pattern. Both numerical coefficients and right-hand sides differ between every pair.

## A100 measurement

[Machine-readable data](../benchmarks/gpu-batch.json) · [Tested revision](https://github.com/sanjuhs/voltroll/tree/aa0809b384513ec66bbac4d3e4bf6ad1714a3942)

**The 64 × 64 case was the first tested size at which the grouped A100 solve beat single-thread KLU.** Each column of timings below covers all eight distinct Newton systems. Times are median milliseconds over nine warm trials. The first three solve columns include numerical factorization, transfers where needed, corrections and validation. The last column is the separate one-time cost of setting up the grouped GPU solver.

| Cells per circuit | Unknowns each | KLU | Serial CUDA | Grouped CUDA | KLU / grouped | Grouped setup |
|---|---:|---:|---:|---:|---:|---:|
| 8 × 8 | 3,012 | 2.55 | 27.46 | 4.97 | 0.51× | 114 |
| 16 × 16 | 12,036 | 11.89 | 82.54 | 17.71 | 0.67× | 470 |
| 32 × 32 | 48,132 | 76.94 | 354.30 | 80.74 | 0.95× | 2,200 |
| 64 × 64 | 192,516 | 665.60 | 1,565.05 | **355.62** | **1.87×** | 10,107 |

All sizes passed in mode 3 on one NVIDIA A100 SXM4 80 GB. This mode combines the systems into one block-diagonal matrix and uses matching. All corrections on the GPU paths used cuDSS. Host code assembled and validated the systems. The CPU control also performed residual corrections. The largest absolute difference in any component against fresh KLU factors was 2.38 × 10⁻¹³ or less. Peak normalized residual after correction was below 3.16 × 10⁻⁶, with a rejection limit of 1.

At 64 × 64 there were 24,576 BSIM4 transistors per circuit, 913,288 stored coefficients per system and 1,540,128 unknowns across the batch. Grouping was 4.40× faster than eight serial CUDA solves. At the measured difference of about 310 ms per batch against one CPU thread, recovering 10.1 s of GPU setup alone takes about 33 similar batches if the sparsity pattern stays fixed. This rough calculation omits CPU setup, device evaluation and queue waiting. A CPU worker running eight independent KLU solves concurrently is an important unmeasured control.

These results **do not measure a complete transient**. The eight CPU captures used the matrix-only mode and one distinct snapshot per seed. Constructing those snapshots took 67.25 s in the largest case. Repetitions rotate those same inputs. They establish solver throughput under structural reuse. The production ngspice plugin still submits individual systems. Do not apply this ratio to a full-array Monte Carlo grade.

Two earlier experiments failed. cuDSS 0.7.1 rejected matching on uniform batches. After disabling the unsupported combination, the original three layouts failed the residual check. The successful run used a different matrix layout and retained the strict per-component and residual gates. Each grouped solve needed one correction, within the original two-correction limit.

To reproduce on a fresh [CUDA developer worker](benchmarks.md#reproduction), run `BATCH_ONLY=1 bash scripts/gpu-large.sh`. This builds the hook with the optional row scan and sets up the pinned PDK. The smaller standalone command below uses a completed 6 × 8 capture by default.

## Reproduce

Use a trusted Linux x86-64 checkout. After `scripts/gpu-smoke.sh` has built the ngspice hook, installed the cuDSS SDK and fetched the pinned PDK, run

```sh
bash native/batch/bench.sh
```

The script makes no network requests. It compiles a local executable, generates public synthetic 6T circuits, captures matrices and prints one JSON object on success. It requires a C++17 compiler, Python 3, CUDA 12, an appropriate driver and the separately licensed cuDSS 0.7.1 SDK. The executable links the KLU archive built by ngspice. Keep the source tree retained by `scripts/build-ngspice.sh`. The script refuses ambiguous source-tree selection. To override defaults, set any of the following paths explicitly.

| Variable | Default under the source checkout |
|---|---|
| `NGSRC` | The unique `build/src-ngspice-hook.*` directory, including `src/maths/KLU/.libs/libKLU.a` |
| `HOOK` | `build/ngspice-hook/bin/ngspice` |
| `PDK_ROOT` | `build/pdks` |
| `CUDA` | `/usr/local/cuda` |
| `CUDSS` | `native/build/sdk/nvidia/cu12` |
| `BATCH_ROOT` | `build`, where each invocation creates a fresh private `ubatch.*` directory |

On a CPU-only machine, run the following control from a clean checkout with ngspice build prerequisites. The first two commands fetch the required public source and model data. Skip them if those artifacts already exist.

```sh
bash scripts/build-ngspice.sh hook
bash scripts/fetch-sky130.sh "$PWD/build/pdks"
bash native/batch/bench.sh --cpu-only
```

CPU-only mode never claims GPU execution. Default mode exits nonzero if the driver is missing or all checked configurations fail. Executables built from this source depend on separately licensed third-party software. Keep the local build directory, generated models and captured coefficients out of source distributions.

### Larger arrays

Set `BATCH_ROWS`, `BATCH_COLS` (each 1–256) and `BATCH_WORKERS` (1–8) for the array dimensions and number of simultaneous CPU captures. The cohort always contains eight systems. Choose dimensions and concurrency to fit host RAM and the 360 s timeout per ngspice child. The upper input limits do not guarantee those sizes will finish.

```sh
BATCH_ROWS=32 BATCH_COLS=32 BATCH_WORKERS=8 BATCH_FAST=1 bash native/batch/bench.sh
```

Optional `BATCH_FAST=1` checks model-bin selection against the original library with `voltroll.bins.verify` on a 2×2 probe, verifies that all generated instances have the same fixed geometry, then uses the staged model library. A capture-only plugin stops each child at the first eligible matrix with exit status 78. The runner requires the matching diagnostic and a complete matrix. This mode skips completion of the eight transients and their 45 ps measurements. Never load `first.c` into a simulator used for grading. For the default 6×8 size on a local CPU host, all eight captured files were byte-identical to the corresponding full-mode captures. Repeat that check on new toolchains before assuming equivalence for other workloads.

The number of initial conditions grows with the number of SRAM cells. A stock scan of every row for every initial condition can dominate capture time. To evaluate the optional linear-time initial-condition scan, build `hook-rows` in its separate default prefix and point the runner to that build. A local comparison for the 32×32 seed 1 fixture produced byte-identical captures with and without this scan.

```sh
bash scripts/build-ngspice.sh hook-rows
export NGSRC=$(echo "$PWD"/build/src-ngspice-hook-rows.*)
export HOOK="$PWD/build/ngspice-hook-rows/bin/ngspice"
BATCH_ROWS=32 BATCH_COLS=32 BATCH_WORKERS=4 BATCH_FAST=1 bash native/batch/bench.sh
```

## Workload and validation

By default the public generator constructs a 6×8 array containing 288 BSIM4 transistors with a 20 mV standard deviation of independent gate-referred offsets. Each trial uses the combined SKY130A library at the SS corner and 125 °C, 1.6 V, Gear and one solver thread. Seeds 1 through 8 run in fresh directories with four concurrent processes by default. In full mode each CPU transient must complete the fixture's 45 ps sample. The capture plugin saves the first eligible repeated real Newton system, then declines every solve so that ngspice uses its ordinary CPU KLU. The fixture provides a controlled source of realistic stamped matrices. Its read pulse and synthetic RC network do not model a full extracted SRAM design.

In each capture, the original unknown ordering, full compressed sparse column pattern, matrix values and full right-hand side are retained. The runner checks finite inputs, consistent dimensions, canonical indices, identical structure and distinct values. The initial KLU reference performs a fresh numerical factorization per member, checks numerical rank and validates every row. It also tests five negative controls before any timing. A singular two-by-two system, nonfinite matrix, nonfinite right-hand side, changed pattern and incorrect answer must all be detected.

The GPU paths convert the common structure to compressed sparse row form. They gather values into a contiguous array in matrix-major order before every measured solve. Each matrix is general, nonsymmetric and FP64. Each has its own right-hand side.

### GPU configurations

The first choice packs one larger block-diagonal CSR matrix. For matrix index `k`, the runner adds `k × n` to each column and `k × nnz` to each row pointer, then concatenates the eight right-hand sides. This leaves the systems independent and allows cuDSS to apply numeric matching. NVIDIA's [uniform batch interface](https://docs.nvidia.com/cuda/cudss/0.7.1/types.html#c.cudssConfigParam_t.CUDSS_CONFIG_UBATCH_SIZE) instead shares one CSR pattern across eight separate sets of values. For that interface the runner sets `CUDSS_CONFIG_UBATCH_SIZE` before analysis and retains the default index −1.

cuDSS 0.7.1 rejects built-in matching on uniform batches with status 4. Ideal voltage sources in this fixture have zero diagonal entries. A row exchange can bring unit source stamps onto the diagonal while leaving the unknown order unchanged. Given the permutation matrix `P`, the transformed solve is `(P A)x = P b`. Every iterative correction also uses the permuted residual `P (b − A x)`. Acceptance is always computed on the original equations. CPU-only mode checks both the block layout and the rearranged equations against the reference for all eight members.

The runner tries the following modes in order. Each attempt creates fresh solver handles and repeats both GPU methods and the KLU control. Deterministic mode is enabled except for mode 5. The serial cuDSS control always uses the same solver options as its grouped counterpart.

| Mode | Packing | Solver configuration |
|---|---|---|
| 3 | Block diagonal | Built-in matching with zero pivot-replacement threshold |
| 5 | Block diagonal | Global pivoting with `CUDSS_ALG_1`, no matching, zero threshold |
| 0 | Uniform | Source equation exchange and zero threshold |
| 1 | Uniform | Source equation exchange and library default threshold |
| 2 | Uniform | Original equation order and library default threshold |
| 4 | Block diagonal, hybrid | Mode 3 with fresh CPU KLU residual corrections in place of GPU corrections |

The checks and tolerances are identical across attempts. A rejected mode reports diagnostics on stderr. Failure of all modes returns a nonzero status. **Mode 4 is a hybrid CPU/GPU control.** It uses a separate KLU solver to factor the current matrix and solve `A δ = b − A x` from the actual cuDSS answer. The reference solution and its factors are never used for this correction. The cost of fresh CPU factors and corrections is included in both timings.

For each member, the host recomputes the original residual using the captured CSC matrix and checks the maximum over rows

```
ρ = maxᵢ |b − A x|ᵢ / [10⁻¹⁶ + 10⁻¹⁰ (|A| |x| + |b|)ᵢ].
```

Every member must have finite values and ρ ≤ 1. The CPU control allows two corrections with the same KLU factors. GPU solves allow six corrections with the same cuDSS factors. Hybrid mode allows three rounds of fresh KLU corrections. The grouped path corrects the entire group when any member exceeds the bound. Exceeding the correction limit rejects the configuration. Each timed solution must additionally agree component by component with the independently factored KLU reference within `1e−10 + 1e−8 × |reference|` in the variable's native units. The reference and residual checks are complementary. Neither proves equivalence for other timesteps or for a complete nonlinear simulation.

## Interpret the JSON

* `capture_s` is wall time for generating fixtures and obtaining all eight matrices. This includes staging when `matrix_only` is true. It excludes compilation and the solver replay. `workers` applies only to CPU capture.
* `mode`, `packing` and `hybrid` identify the accepted configuration. `row_swaps` counts equation exchanges and `layout_ms` measures one-time CPU construction of the common GPU layout. Failed attempts are excluded from the timings.
* `klu_ms`, `serial_ms` and `batch_ms` are median wall milliseconds for all eight systems combined. Each engine warms up once, then runs nine measurements. The order of the engines rotates, and the assignment of matrices and right-hand sides changes on each repetition. Identical sparsity permits symbolic reuse. Each call recomputes numerical factors. KLU tries numeric refactorization and can repivot on failure.
* Timers include packing the GPU values, host-device copies, numerical refactorization, the solves, synchronization, validation, any residual corrections and comparison against the reference. KLU reads its existing CSC inputs directly. Both GPU paths synchronize and check cuDSS status after each phase. The serial GPU path processes one matrix at a time on a single device.
* `serial_setup_ms` and `batch_setup_ms` cover GPU allocations, descriptor setup, an initial upload and symbolic analysis. They exclude context initialization and can include first-use library overhead. They are outside the repeated timers.
* `*_initial_ratio` records the largest ρ before correction. `*_residual_ratio` records the largest accepted ρ. `*_max_abs_diff` reports the largest absolute difference against KLU over all voltages and currents. `*_corrections` counts extra solve calls across warm-up and repeats, excluding initial reference construction. A grouped cuDSS correction call covers eight systems. `serial_klu_corrections` and `batch_klu_corrections` count CPU-corrected systems individually.
* Compare `serial_ms / batch_ms` to assess the benefit of grouping on the GPU. Compare `klu_ms / batch_ms` to assess improvement over this single-thread CPU control. A ratio below 1 means the GPU batch took longer. Report both comparisons.

A local CPU control produced eight distinct matrices, each with 2,260 unknowns and 10,700 stored coefficients. It exercised all five negative controls. These timings exclude ngspice startup, model evaluation, adaptive stepping, queue formation, layout verification and the rest of the simulation. This executable replays isolated linear systems offline. A production scheduler would need independent circuits ready at the same time, revalidation of every step and per-circuit fallback before this could influence rewards.
