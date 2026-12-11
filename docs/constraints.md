# Exact elimination of independent gate offsets

A 2,496-transistor synthetic SRAM fixture with one gate-referred mismatch source per FET gives **4,992 fewer unknowns per eligible Newton solve**. On the SKY130A slow corner this changed a captured system from 19,556 to 14,564 equations. This is a reduction in matrix size. Device evaluation, model loading, Monte Carlo trials and adaptive time stepping still run. Measure the whole simulation before selecting this approach for a rollout.

## What changes inside a solve

Consider a real modified nodal system `A x = b` on a particular Newton iteration. For each selected ideal source, let `p` be its positive node, `g` its negative node (a private gate in the fixture) and `k` the current index. In ngspice the branch row and column each have just two entries, +1 at `p` and −1 at `g`. The branch equation gives

```
x[g] = x[p] - b[k].
```

Make a sparse map `T` from retained variables to their original indices. Every gate row of `T` copies its parent's row. Branch rows of `T` are zero. Set `d[g] = -b[k]` and every other entry of `d` to zero. The incidence columns vanish after multiplication by the transpose of `T`. The remaining system and recovery are

```
(Tᵀ A T) y = Tᵀ (b − A d)
x₀         = T y + d
x[k]       = (A x₀)[g] − b[g]
```

All other entries of `x` equal `x₀`. This is substitution followed by summation of the affected KCL rows, valid for a nonsymmetric Jacobian as well. It preserves the gate-referred source equation in exact arithmetic. Changing a BSIM parameter such as `delvto` would require independent model validation since the gate terminal voltage affects other currents and charges.

The automatic selector accepts only exact, symmetric, two-entry ±1 branch stamps. Parents can be shared. Gate and branch indices must be distinct from all the other selected indices. Both source terminals need a matrix index. Grounded, dependent, loaded or unsupported branches remain in the system. Selection is algebraic and does not require matching source names. Each call checks the sparse pattern and the chosen stamps. A changed stamp in a reused plan causes refusal. A changed pattern triggers fresh analysis in C++ and requires a new Python plan. Symbolic maps are reused across changing Newton values. No transistor, capacitance, resistance or transient history is removed from the simulator.

## Run the integrated CPU control

Use Linux with a C++17 compiler and SuiteSparse KLU headers and libraries (e.g. Debian `libsuitesparse-dev`). Use a matching, isolated KLU ABI and the project's hooked ngspice build. Run these from the repository root. Use a fresh directory for each experiment.

```sh
python -m pip install -e '.[test]'
scripts/build-ngspice.sh hook "$PWD/build/ngspice-hook"
ng="$PWD/build/ngspice-hook/bin/ngspice"
umask 077
mkdir -p build
run=$(mktemp -d "$PWD/build/fold.XXXXXX")
c++ -std=c++17 -O3 -fPIC -shared -DVR_FOLD_KLU -I/usr/include/suitesparse \
  native/constraint_fold.cpp -lklu -o "$run/fold_klu.so"
VOLTROLL_TEST_FOLD="$run/fold_klu.so" python -m pytest -q tests/test_constraints.py
python scripts/mismatch_example.py "$run/example.sp"
python scripts/check_constraints.py "$ng" "$run/fold_klu.so" "$run/example.sp" --pairs 3
```

The example is a fresh synthetic 26×16 6T array with a short read pulse, distributed RC rows and columns, random gate offsets, and simple BSIM4 models. It is a matrix fixture only. To use the combined SKY130A library, add a separate run with the following commands.

```sh
python scripts/mismatch_example.py "$run/sky.sp" \
  --sky130 "$PDK_ROOT/sky130A/libs.tech/combined/sky130.lib.spice"
python scripts/check_constraints.py "$ng" "$run/fold_klu.so" "$run/sky.sp" --pairs 3
```

The check alternates control and plugin order. Both use the same patched executable, one thread, a fresh output file and binary transient output. It checks completion at 60 ps and all available signals on the same accepted time grid (absolute time tolerance 1e−22 s). Its diagnostic signal comparison uses relative tolerance 1e−8 and absolute tolerance 1e−11 in the signal's native units. These are experiment-specific comparisons. A separate normal invocation is needed for ngspice `.measure` commands because binary batch output disables them.

For the private grade harness, put the patched executable first in PATH and give `--plugin "$run/fold_klu.so"` to a fresh ngspice replay. Count actual accepted solves. This option is experimental. The adapter uses CPU assembly with a separately factored KLU system and reuses symbolic and numeric structures. The host hook checks the reconstructed full solution against the original matrix. An unsupported system, singular factorization, missing plugin or failed residual goes through stock KLU. The first factorization, DC operating point and reorder paths stay on stock ngspice. Small backward error alone cannot guarantee equal trajectories in an ill-conditioned or nonlinear problem.

## Use a GPU solver on the reduced matrix

Compile the forwarding variant without KLU and point it at the trusted cuDSS library from the native build. The CPU performs the substitution in this variant. Only the reduced linear solve is forwarded. Use the same CUDA runtime library paths as for the native cuDSS tests.

```sh
c++ -std=c++17 -O3 -fPIC -shared native/constraint_fold.cpp -ldl -o "$run/fold.so"
export VOLTROLL_FOLDED_SOLVER="$PWD/native/build/libvoltroll_cudss.so"
python scripts/check_constraints.py "$ng" "$run/fold.so" "$run/sky.sp" --pairs 3
```

`VOLTROLL_FOLDED_SOLVER` must be an absolute path to a trusted v1 library. Do not take it from a candidate submission. If all hook calls fall back, the script stops with an error. The same adapter can be used by any host implementing the VoltRoll v1 ABI and validating full residuals. Device memory limits, transfer costs and the GPU crossover point remain to be measured.

## CUDA assembly and differential benchmark

The Python CUDA backend computes all entries of both reduced arrays, `TᵀAT` and `Tᵀ(b − A d)`, for multiple systems that share a CSC pattern. It uses a CuPy FP64 kernel and requires a working NVIDIA driver, CUDA 12 runtime, NVRTC, NumPy and SciPy. It does not require OpenCL. Run the synthetic benchmark from the source checkout.

```sh
python3 -m pip install -e '.[cuda,test]'
PYTHONPATH=. python3 scripts/bench_constraints.py
python3 -m pytest -q tests/test_constraints_cuda.py
```

The script defaults to CUDA and fails if no device is available or a differential check fails. It prints one JSON object on success. The explicit `--backend numpy` and `--backend opencl-cpu` options exercise the harness on CPU. To evaluate private captures from the next section, use `python3 -m voltroll.constraints "$run/a.bin" --backend cuda`. Keep private matrices off shared benchmark hosts.

For each output slot, one CUDA thread gathers a fixed sequence of terms. The map from that slot to its input positions persists on the device for the lifetime of the plan. There are no inter-thread floating-point reductions or atomics. The kernel disables fused multiply-add contraction. Input rows concatenate the current numerical CSC entries, right-hand side and a unit constant. The regular `assemble_many` API checks each system, transfers those rows, waits for all outputs on the host and reconstructs the reduced CSC matrices and right-hand sides. `solve_many` additionally solves the reduced systems and recovers every original voltage and branch current on the host by default.

**Scope of the benchmark.** Five cases exercise 58 synthetic systems. The source-count and batch-size pairs are (9, 1), (96, 16), (2,496, 1), (2,496, 32) and (12,288, 8). The examples are banded nonsymmetric matrices with shared parents, varying coefficients and known solutions. Their deliberately regular structure eliminates two of every three unknowns. Real RC networks and BSIM4 models can have many more retained internal nodes, as the captured SKY130A case below illustrates.

* `numpy_ms` and `backend_ms` report median wall time per batch after warm-up, alternating execution order over five repeats by default. They include packing, checks, reconstruction and any host transfers.
* `setup_and_first_ms` measures setup with already identified source triples plus one assembly. The first case can also include CUDA initialization and compilation. Later cases may reuse cached kernels.
* `resident_ms` reports the CUDA event interval per launch over at least 20 launches on prepacked buffers resident on the device. It excludes transfers and sparse object reconstruction. Use the wall times above when comparing the normal host API.
* The script checks output counts, CSC indices and every numerical slot against NumPy, then compares recovered solutions to both full CPU SuperLU solves and the known inputs. Assembly tolerance is 10⁻¹³ relative plus 10⁻¹⁵ absolute, solution tolerance is 10⁻¹⁰ relative plus 10⁻¹² absolute, and the full-system backward error must be at most 10⁻¹⁰. Numerical solves and independent comparisons run outside the assembly timers.

This benchmark covers assembly only. It does not time transistor evaluation, sparse factorization, a transient, a grader or a rollout. The Python CUDA path is independent of the in-process C++ adapter above.

## Batched OpenCL assembly and independent numerical comparison

Capture a single eligible system for analysis. This plugin always declines so ngspice continues via KLU. Captures contain circuit coefficients. Keep them private. The binary format is for little-endian Linux with 32-bit indices and IEEE doubles.

```sh
cc -O2 -fPIC -shared scripts/capture-mna.c -o "$run/capture.so"
(
  cd "$run"
  printf 'set ngbehavior=hsa\nset ng_nomodcheck\nset num_threads=1\n' > .spiceinit
  OMP_NUM_THREADS=1 VOLTROLL_LINEAR="$run/capture.so" VOLTROLL_CAPTURE="$run/a.bin" \
    "$ng" -b "$run/example.sp" > capture.log 2>&1
)
python -m voltroll.constraints "$run/a.bin" --repeats 15
python -m pip install -e '.[gpu]'
python -m voltroll.constraints "$run/a.bin" --backend gpu --repeats 15
```

Pass multiple files with the **same CSC structure** to assemble different trials together. Every OpenCL work item gathers and sums all contributions to one matrix or right-hand-side slot in one trial. No floating-point atomics are required. The gather maps stay on the device. Each call transfers independent input and output arrays. `--backend gpu` requires a real OpenCL GPU with `cl_khr_fp64`. Use `--backend opencl-cpu` for an explicit CPU OpenCL check. Reduced solves use SciPy SuperLU by default, or a trusted native library via `--solver /absolute/path/to/libvoltroll_cudss.so`. The optional cuDSS solver receives the assembled matrix through host memory. The benchmark compares the recovered voltages and branch currents to a full SuperLU solve. It reports the worst componentwise backward error

```
maxᵢ |(Ax − b)ᵢ| / max((|A| |x| + |b|)ᵢ, smallest normal FP64).
```

If this error exceeds 1e−10 the Python implementation tries one correction with the original residual and the same reduced matrix. A second exceedance, mismatched sparse pattern, nonfinite value, or mismatch against the independent full solve aborts the benchmark. SuperLU reuses the numerical factors for the correction. This offline Python check is independent of the in-process native hook.

## Local observations

The reproduction above used the synthetic example with seed 42, ngspice 47, Gear, one thread, a 60 ps transient and slow SKY130A at 125 °C. The combined model file had SHA-256 `48de7c677e2c6e7d09b2559279de9f818be71010a4aa933d728eb4db3b133c84`. The host had a four-core CPU quota with other concurrent work. The adapter used SuiteSparse 7.10.1 KLU. No GPU was available.

| Alternating pair | Stock path, seconds | Fold + KLU, seconds | First run |
|---|---:|---:|---|
| 1 | 34.284 | 25.148 | Stock |
| 2 | 23.741 | 21.536 | Fold |
| 3 | 23.484 | 26.688 | Stock |
| Median | 23.741 | 25.148 | |

All three pairs matched across 14,564 saved signals and 81 timestamps. The largest absolute signal difference was 5.382 × 10⁻¹³ in the signal's native units. Each folded run accepted 195 of 200 eligible solves. Five failed the host residual check and were recomputed by stock KLU. **The median whole-process time increased.** The spread and small sample size make this a correctness check. It provides no evidence to enable this adapter by default for V3.

A separate offline measurement used the first eligible captured system from the same fixture and one warm-up followed by 15 alternating repetitions. The timer excluded one-time symbolic schedule setup, included assembly, reduced factorization, recovery, validation and any correction, and used SciPy SuperLU in both paths. The stored CSC entries decreased from 92,724 to 80,244.

| Assembly | Full SuperLU median | Folded median | Worst componentwise error | Setup |
|---|---:|---:|---:|---:|
| NumPy | 27.83 ms | 25.31 ms | 3.29 × 10⁻¹⁶ | 130 ms |
| PoCL CPU OpenCL | 26.40 ms | 25.36 ms | 3.19 × 10⁻¹⁶ | 271 ms |

The OpenCL run tested the FP64 kernel on a CPU. Neither offline result measures KLU refactorization, GPU performance, the full 6T workload or rollout throughput. A useful next experiment would compare longer transients on a quiet host with parse, device load, assembly, transfer and solve time recorded separately.

## Why the reference still uses explicit gate offsets

A source from the original gate to a private gate imposes `Vprivate = Vgate − Δ`. It affects all voltage-dependent terminal currents and charges. Adding Δ to the signed BSIM4 `delvto` parameter changes threshold-related terms inside the model. These operations need a waveform comparison.

We tested a 1.8 V inverter with 12 fF load, 1 ns edges, a 0.5 ps maximum step and KLU/Gear. One device at a time received a signed ±25 mV offset. The control offset was zero. A private copy of each pinned 1.8 V wrapper retains the original threshold expression and accepts an extra additive term. Both arms use the same diagnostic tolerances, tighter than the replay settings. The table reports worst absolute differences between the source and parameter implementations, over the two sampled output voltages and both 0.9 V crossing times.

| Process, temperature | Voltage difference | Crossing time difference |
| --- | ---: | ---: |
| TT, 27 °C | 13.368 mV | 1.990 ps |
| SS, 125 °C | 13.883 mV | 1.884 ps |
| FF, −40 °C | 14.149 mV | 2.180 ps |

[All readings](../benchmarks/delvto.json) include zero-offset controls. This is a counterexample to treating the substitution as lossless. It does not estimate how often SRAM logic or yield would change. Run with the source checkout installed and ngspice 47 on PATH.

```sh
for c in tt ss ff
do
  python scripts/check_delvto.py "$PDK_ROOT/sky130A/libs.tech/combined/sky130.lib.spice" --corner "$c"
done
```
