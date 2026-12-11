# Real transient linear solves

This experiment replaces a **repeated real sparse factorization and solve** inside ngspice 47. The simulator still evaluates transistor models, stamps parasitics, advances the adaptive time grid, updates device history and decides Newton convergence. The same linear solver ABI is available to the [Xyce adapter](../xyce_native). No deck edits or modified error tolerances are required. Keep the stock, pinned verifier for authoritative grading.

## Run it

Run the following from the project root on Linux x86-64. The build script expects Git, GCC/G++, Make, m4, Autoconf, Automake, Libtool, Bison, Flex and Python 3. It pins the ngspice source and refuses to apply the hook if the source hash differs. Each installation needs a fresh prefix.

```sh
scripts/build-ngspice.sh stock
scripts/build-ngspice.sh hook
HOOK="$PWD/build/ngspice-hook/bin/ngspice"
STOCK="$PWD/build/ngspice-stock/bin/ngspice"
make -C native test-ngspice NGSPICE="$HOOK"
```

The CPU tests cover a nonsymmetric system with an ideal source, a changed numeric matrix, a changed sparsity pattern, rejected invalid answers, an unavailable plugin and a transistor inverter transient with a 17 mV gate offset. A small dense CPU implementation exercises the hook and fallback paths. It exists for testing only. To compare against the separate stock binary with actual SKY130A BSIM4 models, run

```sh
python3 native/tests/check_ngspice.py "$HOOK" "$PWD/native/build/test_backend.so" \
  --stock "$STOCK" --sky130-lib "$PDK_ROOT/sky130A/libs.tech/combined/sky130.lib.spice"
```

### NVIDIA backend

Use a CUDA 12.9 compatible NVIDIA driver and a GPU with sufficient FP64 throughput and memory for LU fill. The dependencies below are separately licensed NVIDIA packages. The VoltRoll repository includes no NVIDIA SDK or binary. The optional backend uses the cuDSS host API and needs no separate device compiler invocation.

```sh
python3 -m pip install --no-deps --target "$PWD/native/build/sdk" -r native/cuda-requirements.txt
make -C native cuda
CUDA_VISIBLE_DEVICES=0 make -C native test-cuda-ngspice NGSPICE="$HOOK"
```

The GPU test requires actual accepted results and zero fallbacks. Add `VR_SKY130_LIB=/absolute/path/to/sky130.lib.spice` to run the three corners on the combined library. To run an individual trusted deck on device 0, use

```sh
N="$PWD/native/build/sdk/nvidia"
CUDA_VISIBLE_DEVICES=0 \
LD_LIBRARY_PATH="$N/cu12/lib:$N/cuda_runtime/lib:$N/cublas/lib:${LD_LIBRARY_PATH:-/usr/lib}" \
VOLTROLL_LINEAR="$PWD/native/build/libvoltroll_cudss.so" \
OMP_NUM_THREADS=1 "$HOOK" -b /absolute/path/to/trusted.cir
```

For a replay, put the patched binary directory first on the **trusted grader's** PATH and use those same library and plugin environment variables inside its runtime. Configure a single simulation thread per process, KLU, and a single CUDA device per trial. Mount libraries read-only outside candidate-controlled directories. The plugin has native process privileges. Never accept its path, the loader search path or its code from a candidate.

At normal exit the host writes `voltroll_linear accepted=N fallback=M rejected=R` to stderr. Counts cover eligible solves only. Rejections are a subset of fallbacks. With the cuDSS plugin, zero accepted solves means no successful GPU offload. A solver exit code, a missing summary, or a CPU fallback cannot establish a GPU speedup. Remove `VOLTROLL_LINEAR` to use stock KLU behavior in the patched executable. The process reads the setting once.

## What changes numerically

Let the transient circuit obey `dQ(v)/dt + I(v) − u(t) = 0`, including voltages and branch currents in the unknown vector. At an attempted step the integration method supplies a derivative coefficient and history term. For a Newton iterate `vₖ` the Jacobian is `J = α₀ ∂Q/∂v + ∂I/∂v`. ngspice already stamps the system for the next iterate as `J x = b`. The hook solves this assembled system, without treating the right-hand side as a second Newton correction.

* The matrix can be nonsymmetric, indefinite and have structural zeros on its diagonal. The plugin constructs sorted CSR from KLU's CSC once per pattern and keeps a permutation to refresh values in linear time. It checks both index arrays on every call. It requests general FP64 LU, matching, deterministic execution and a zero replacement-pivot threshold.
* Host and device workspaces, the cuDSS handle and symbolic analysis survive repeated steps with the same pattern. Every solve refreshes numeric entries and the right-hand side. The first call runs factorization. Subsequent calls request refactorization. With the default ordering, [cuDSS 0.7.1](https://docs.nvidia.com/cuda/cudss/0.7.1/types.html) can treat refactorization as another numeric factorization. Analysis is still reused.
* The host checks every row of the original system against `|Ax − b|ᵢ ≤ 1e−16 + 1e−10 (|A||x| + |b|)ᵢ`. Nonfinite values, library errors and residual failures trigger the normal CPU path with the original right-hand side. A library/device exception disables GPU execution for the rest of the process. A small backward error alone cannot guarantee a small forward error or the same circuit trajectory.
* The patch only enters the repeated factorization branch of NIiter for real KLU transients with an existing KLU factorization, zero diagonal gmin loading, identity node mapping and no sensitivity analysis. Fresh ordering, DC initialization, AC, and unsupported cases stay with ngspice. The host solver keeps its previous pivot pattern for fallback refactorization. It does not consume numeric factors from an offloaded step. GPU time, including solve and transfer, appears under ngspice's decomposition timer.

## Qualification

The test deck covers a small circuit. Recheck identical full extracted decks on stock and patched binaries, including all corners, Monte Carlo seeds, time windows, failures and measured values. Preserve the complete transient. Compare end-to-end wall time, numeric results, accepted and rejected steps, peak device memory, host CPU time and throughput under contention. Include startup cost. One device can lose to CPU KLU on small sparse matrices, especially when many processes compete for memory. The plugin copies numeric values and vectors over PCIe and synchronizes at each phase for error checks. Device stamping, topology conversion and the residual check can dominate. No automatic promotion to grading occurs.

## ABI

`vr_host.h` is a single-translation-unit C/C++ host for one simulation thread. `vr_solve_csc_v1` takes 32-bit signed dimensions and zero-based CSC arrays, FP64 values, one contiguous FP64 right-hand side and separate output storage. The callee must leave inputs unmodified. Return 1 to request validation or 0 to decline. Always commit the output only when `vr_try_solve` succeeds. Keep fast-math disabled and assertions enabled for the C and C++ test executables.

## NVIDIA cuDSS dependency notice

The following notice applies to the separately acquired NVIDIA deliverables.
> NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
> LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
> SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS
> PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
> NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
> DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
> NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
> NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
> LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
> SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
> DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
> WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
> ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
> OF THESE LICENSED DELIVERABLES.
>
> U.S. Government End Users.  These Licensed Deliverables are a
> "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
> 1995), consisting of "commercial computer software" and "commercial
> computer software documentation" as such terms are used in 48
> C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
> only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
> 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
> U.S. Government End Users acquire the Licensed Deliverables with
> only those rights set forth herein.

## Optional GPU reuse experiment

Build with `make -C native cuda-reuse` and select `libvoltroll_cudss_reuse.so`. This variant keeps the last factors on the device and first tries the new right-hand side with those factors. It forms the residual using the **current** matrix on the CPU. Up to four corrections use GPU triangular solves. A changed pattern, tiny right-hand side, stalled progress or inadequate accuracy forces a fresh factorization. An accepted correction must meet half the host residual bound before the normal independent check. These checks cannot rule out a singular system with a consistent right-hand side or bound forward error on an ill-conditioned matrix.

This variant was compiled with cuDSS 0.7.1 and its correction logic tested using a known CPU inverse. The [second A100 run](../docs/gpu-suite.md) passed its signal checks. Reuse increased wall time to 20.88 s against a 13.70 s CPU control on the 2,496-FET case. Set `TEST_REUSE=1` when running the GPU smoke script on a new worker to include it. Compare against the [CPU KLU variant](../docs/refine.md) and standard KLU before deciding to use it.
