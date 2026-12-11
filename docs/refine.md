# Reusing KLU factors during a transient

This experimental **CPU** backend tries to avoid repeated sparse LU factorizations inside ngspice 47. It uses the same host interface as the CUDA backend. It does not require a GPU. Select a single backend for each comparison and keep the original solver for authoritative results.

## Build and run

On Linux, install the SuiteSparse development headers and libraries (Debian package `libsuitesparse-dev`), a C++17 compiler and the [ngspice hook](../native/README.md). Build in the repository root without fast-math.

```sh
python3 -m pip install -e '.[test]'
mkdir -p native/build
c++ -O3 -std=c++17 -fPIC -shared -I/usr/include/suitesparse \
  native/refine.cpp -lklu -o native/build/refine.so
PLUGIN="$PWD/native/build/refine.so"
HOOK="$PWD/build/ngspice-hook/bin/ngspice"
VOLTROLL_TEST_REFINE="$PLUGIN" python3 -m pytest -q tests/test_refine.py
```

For a reproducible synthetic 6T fixture, first rebuild with the extra compiler flag `-DVR_REFINE_STRICT` to avoid the default mode's known discrepancy below. Then compare all available binary transient waveforms using the same executable with the plugin disabled and enabled. Use a fresh directory.

```sh
umask 077
run=$(mktemp -d "$PWD/build/refine.XXXXXX")
python3 scripts/mismatch_example.py "$run/fixture.sp"
python3 scripts/check_constraints.py "$HOOK" "$PLUGIN" "$run/fixture.sp" --pairs 3
```

To evaluate trusted full decks, use `VOLTROLL_LINEAR="$PLUGIN" OMP_NUM_THREADS=1 "$HOOK" -b file.cir` in a private working directory with the appropriate model settings, or put the patched ngspice first on the worker PATH and pass `--plugin "$PLUGIN"` to a fresh ngspice replay. Leave `VOLTROLL_LINEAR` unset for the control. Use separate processes, identical inputs, fresh output directories and the same CPU allocation. Require the `voltroll_linear` summary for the enabled run and record its accepted, fallback and rejected counts. The separate `voltroll_reuse` summary reports reuse and fresh attempts per sparse pattern, before host validation. Never load a plugin from an untrusted submission.

## When a new factor is needed

For the current real Newton system `A x = b`, the plugin keeps a KLU factorization of an earlier matrix `M` in the same simulator thread. A sparse pattern consists of the dimension, entry count, column offsets and row indices. The first eligible call and every pattern change trigger fresh symbolic analysis and factorization. Otherwise, with the original current right-hand side, the plugin computes

```
x₀ = M⁻¹ b
rⱼ = b − A xⱼ
xⱼ₊₁ = xⱼ + M⁻¹ rⱼ
```

Here the inverse denotes triangular solves. The current Jacobian and right-hand side still come from ngspice on every iteration. Each component must satisfy

```
|rⱼ|ᵢ ≤ 0.5 × [10⁻¹⁶ + 10⁻¹⁰ (|A| |xⱼ| + |b|)ᵢ].
```

The plugin attempts at most four corrections. It requests fresh numeric factors when the largest absolute right-hand-side entry is at most 10⁻¹², when a solve fails, when the residual or its scale is nonfinite, when a row exceeds 10⁸ times the bracketed bound, or when four corrections are insufficient. With unchanged structure it tries KLU numeric refactorization first. If that fails, it discards the old numeric factors and tries full numeric factorization. A failed fresh solve resets the plugin plan and returns to the simulator. Unsupported inputs are declined. The host independently validates every proposed solution against the original system using the bracketed bound. Host rejection routes the solve back to the simulator's stock KLU path. DC initialization, ordering, time integration, device evaluation and Newton stopping criteria stay under ngspice control.

Small residuals certify backward accuracy for the current right-hand side. They cannot prove uniqueness, detect every consistent singular system, guarantee small forward errors in an ill-conditioned circuit, or certify identical adaptive trajectories. Always check time grids, measurements and final verdicts against a control. The mode can add work when the matrix changes quickly or triangular solves dominate.

## Paired CPU observations

A private 21 ns TT diagnostic used one extracted ROM payload, a specialized SKY130A model library in **both** arms, Gear, a single thread and the same hooked ngspice 47 executable. The control used built-in KLU with the hook disabled. The plugin used external SuiteSparse 7.10.1 KLU. This comparison therefore includes the library implementation difference. The shared host had a four-core CPU quota and concurrent work. Each row records ngspice's own `rusage all` counters in seconds. These exclude the subsequent raw-file write and container overhead.

| Pair | First arm | Control elapsed | Reuse elapsed | Control transient | Reuse transient | Control factor + solve | Reuse factor + solve |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Control | 12.071 | 9.162 | 9.699 | 6.834 | 6.406 | 3.708 |
| 2 | Reuse | 11.714 | 9.452 | 9.491 | 7.235 | 6.353 | 4.002 |
| 3 | Control | 11.641 | 12.326 | 9.725 | 9.269 | 6.548 | 5.082 |
| Median | | 11.714 | 9.452 | 9.699 | 7.235 | 6.406 | 4.002 |

The median elapsed ratio was **1.24×**. The third paired run was slower overall with reuse. Combined factor and solve time is reported because the hook charges triangular solves and residual checks to the factor timer. Each enabled run used existing factors for 354 of 582 eligible solves and fresh factors for 228. All 582 were accepted by the host. All six runs took 584 transient iterations, 240 accepted timepoints and four rejected timepoints.

The raw files had matching vector names and dimensions. By matching sample index, maximum absolute deviations across the three pairs were 1.447 × 10⁻⁹ V over 7,624 voltage traces, 1.567 × 10⁻¹³ A over ten current traces and 2.082 × 10⁻²¹ s on the time grid. The trajectories differed at floating-point precision. The fixture and short diagnostic do not establish a full-grade speedup. A full comparison requires every physical gate and continuous simulation over all required payloads, corners and mismatch trials.

## Additional controls and a known discrepancy

The default plugin passed the three-corner SKY130A inverter checks for output levels and delay. On the separate 2,496-device synthetic 6T fixture using generic BSIM4 models, the default plugin **failed** the waveform comparison. Of 573,156 signal samples, 4,170 exceeded the check's relative 10⁻⁸ plus absolute 10⁻¹¹ bound. The largest difference among violating samples was 1.079 × 10⁻¹⁰. Keep this as a negative control.

Compiling with `-DVR_REFINE_STRICT` changes the multiplier in the reuse acceptance test from 0.5 to 0.0005. It preserves the simulator settings and the host check. One stricter fixture pair passed with a maximum difference of 2.105 × 10⁻¹³, four residual fallbacks and 208 accepted solves. Elapsed time increased from 2.81 to 3.74 seconds. A separate stricter ROM run reused 295 of 582 factors. The paired speed figures above apply only to the default setting. Neither mode is qualified for signoff.
