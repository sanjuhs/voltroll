# What changed on one A100

[Measured data](../benchmarks/gpu-suite.json) · [Exact revision](https://github.com/sanjuhs/voltroll/tree/5b60a71f3b61bd89a2389da6facd3d77f33f9801) · [Size sweeps](gpu-scale.md)

The strongest result was for independent Level 1 trajectories. Full SKY130A simulation still favored CPU KLU in each complete comparison. The extra physical kernels cover specific calculations and have separate CPU references. No speed ratio below describes an entire grade.

## Independent 6T transients

One Intel Xeon Platinum 8275CL host with a four-thread PoCL cap and one A100-SXM4-80GB ran the same FP64 current equations, six threshold offsets per lane and twelve cycles per cell. The timer covers the warm simulator call, including transfers. It excludes input generation and the independent ngspice runs. Five trials alternated the order of CPU and GPU execution. Reported values are medians.

| Cells | CPU OpenCL | CUDA | CPU / CUDA |
|---:|---:|---:|---:|
| 16 | 11.23 ms | 15.12 ms | 0.74× |
| 128 | 23.01 ms | 15.14 ms | 1.52× |
| 1,024 | 186.73 ms | 15.58 ms | 11.99× |
| 4,096 | 778.43 ms | 16.70 ms | **46.60×** |

All saved GPU and CPU voltage samples agreed exactly on this machine. The separate Level 1 ngspice comparison covered eight lanes per size. Peak sampled voltage error was below 45 nV with identical sampled Q and QB logic. This model omits real SKY130A device physics, shared wires and sense circuitry. A lane is an independent trajectory.

## Coupled SKY130A BSIM4 transient

Each pair used 2,496 transistors and explicit per-device DC gate offsets, an SS 125 °C library, Gear integration and an initialized 60 ps read fixture. Both processes used the same hooked ngspice 47 binary. The control disabled the plugin. Each timing includes startup and output. Each pair was run once, CPU first. The GPU performed only eligible linear solves. See [the earlier run and numerical thresholds](benchmarks.md#full-bsim4-models-and-a-sparse-solver).

| Linear path | CPU KLU | With CUDA | Accepted / returned to CPU | Max signal delta |
|---|---:|---:|---:|---:|
| cuDSS | 14.10 s | 16.81 s | 195 / 5 | 4.64 × 10⁻¹³ |
| cuDSS with factor reuse | 13.70 s | 20.88 s | 198 / 2 | 3.20 × 10⁻¹¹ |
| Gate constraint reduction before cuDSS | 13.65 s | 16.67 s | 194 / 6 | 5.28 × 10⁻¹³ |

Every comparison included the time grid, 81 samples and 14,564 signals. Deltas are in each signal's units, volts or amperes. The failed residual checks triggered CPU recovery inside the measured process. The reuse variant recovered fewer solves but took longer overall. Do not enable these experimental plugins by default for this workload. [The batch experiment](gpu-batch.md) separately tests the cost of solving eight matrices together.

## Physical and algebraic calculations

These cases use generated data. Timings in the table are milliseconds. They cover distinct operations and cannot be added into a rollout estimate.

| Operation | Size | CPU | CUDA | Scope |
|---|---|---:|---:|---|
| [Spacing query](geometry.md) | 71,786 rectangles | 624.90 | 0.668 | One native KLayout isolated check vs warm CUDA query on prepared boxes. CPU index construction cost another 20.73 ms for the CUDA path. |
| [MOS signature](lvs.md) | 3 graphs of 196,608 devices | 265.61 | 22.30 | Six refinement rounds on parsed graphs, including host sort and transfers. Equal signatures still require Netgen. |
| [Antenna arithmetic](antenna.md) | 1,572,877 stage/net pairs | 17.12 | 9.17 | Individual groups, including transfers. Input preparation cost 4.23 ms separately. |
| [RC reduction](pex.md) | 8 complete synthetic decks | 82.19 | 95.42 | Includes parsing and reassembly. The whole operation slowed down. |
| Star transformation | 65,536 degree-six stars | 15.09 | 4.30 | Only the passive algebra on isolated stars. |
| [Constraint assembly](constraints.md) | 8 systems, 12,288 sources each | 15.42 | 12.45 | Input and output transfers included, no linear solve. |
| [Placement wire length](hpwl.md) | 23 placements, 32,771 nets | 204.57 | 3.78 | NumPy reference vs warm CUDA with fixed connectivity. |

GPU setup and initial kernel compilation can exceed the time saved on a single invocation. Geometry compared 45 additional boundary and randomized cases against a direct oracle. The known-gap fixture also matched KLayout's count of 16,089 close pairs. It checks a restricted spacing predicate. It does not evaluate a foundry deck. The PEX benchmark verified the resulting conductance and capacitance matrices. These timings exclude Magic extraction. The connectivity prefilter identified the rewired gate and returned `unresolved` on an equivalent relabeling. [Yosys and OpenROAD](digital.md) ran separately on a CPU.

## Reproduce

Use a clean checkout at the linked revision with the [CUDA build prerequisites](benchmarks.md#reproduction) and an activated virtual environment. The script installs dependencies, fetches public sources, builds locally and returns nonzero if any subtest fails.

```sh
bash scripts/gpu-suite.sh
```

The run used CUDA 12.9.1, driver 595.112.13, cuDSS 0.7.1.6 and CuPy 13.6.0. All nine groups exited successfully. The Python suite passed 247 tests and 21 subtests, with five skips for external Xyce, the CPU folding adapter and CPU refinement. PyOpenCL emitted one compiler warning. These counts apply to the linked revision and environment.
