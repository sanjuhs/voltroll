# What accelerated and what did not

Three experiments separate the cost of parsing models, the cost of a sparse solve inside a complete simulator, and the throughput of thousands of independent trajectories. All numbers are short engineering diagnostics. No complete V3 SRAM PVT and Monte Carlo suite has been reproduced here. The public package contains no reference submission.

## A100 hardware run

[Aggregate records](../benchmarks/a100.json) · [tested source](https://github.com/sanjuhs/voltroll/tree/7b8987e52331439ca4e9f0d7baa6fe4fee8e25a7)

One NVIDIA A100 SXM4 80 GB, driver 595.112.13, CUDA 12.9.1, CuPy 13.6.0, cuDSS 0.7.1.6. The smoke script exited zero. The NVIDIA driver banner reports maximum supported CUDA, which can differ from the installed toolkit.

### Full BSIM4 models and a sparse solver

For an inverter using real SKY130A model cards, output low, high and delay matched CPU KLU within [the test thresholds](../native/tests/check_ngspice.py). The GPU solver accepted 1,465 transient systems at TT 27 °C, 1,459 at SS 125 °C and 1,464 at FF −40 °C. No eligible solve fell back. This tests correctness on a tiny circuit.

The larger [electrical fixture](../scripts/mismatch_example.py) couples 26 × 16 cells to RC lines, for 2,496 transistors and 2,496 independent gate-offset sources. It uses seed 42, a 1.6 V supply, a 60 ps analysis and 125 °C. The SKY130A case uses the slow corner. There is a short read pulse with initialized storage. It lacks a compiler's full periphery, extracted layout and continuous sequence of operations. The controls use a single CPU thread and the same hooked binary with the plugin disabled. Every row is a single pair on the GPU host, CPU first, in fresh processes. Times include startup and writing binary output. One pair cannot establish a stable speed ratio.

| Model and trial | CPU KLU | Trial | Accepted | CPU fallbacks | Largest absolute difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generic BSIM4, cuDSS | 1.658 s | 3.444 s | 204 | 8 | 1.035 × 10⁻¹³ |
| SKY130A, cuDSS | 13.377 s | 16.840 s | 195 | 5 | 4.635 × 10⁻¹³ |
| SKY130A, exact gate substitution then cuDSS | 13.444 s | 16.037 s | 194 | 6 | 5.281 × 10⁻¹³ |

All fallbacks above resulted from the residual check and are included in the times. Both SKY130A comparisons checked 14,564 signal vectors across 81 accepted samples, with an additional time vector. [The checker](../scripts/check_constraints.py) validates variable names, completion, the time grid to 10⁻²² s and signals to 10⁻¹¹ absolute plus 10⁻⁸ relative. The maximum combines voltages in volts and branch currents in amperes. These waveform checks are independent of the grade. In the script's output `folded` is the plugin arm, which only includes gate elimination when `fold.so` is selected.

The standard GPU plugin was **26% slower** than the paired KLU control on SKY130A. It keeps symbolic analysis on device but moves matrix values, right-hand side and solution at each eligible Newton iteration. It still pays for model evaluation, assembly and time control on CPU. The later optional [GPU factor reuse](../native/README.md#optional-gpu-reuse-experiment) build has no GPU timing yet.

### Isolated cell CUDA kernel

The [kernel](../voltroll/sram.cl) advances a four-node system per lane. The six Level 1 channel currents and analytic derivatives stamp the two cross-coupled inverters and access transistors. For step size h, storage voltages solve the trapezoidal residual `2C(vₙ − vₙ₋₁)/h + I(vₙ) + I(vₙ₋₁) = 0`. Newton iterations eliminate the two bit-line updates and solve a coupled 2 × 2 system before back substitution. Each lane carries capacitor and terminal state across all twelve cycles. Independent lanes can advance in parallel. Timesteps within a lane remain ordered.

| Lanes | First call | Median warm call | Kernel only | Comparison |
| --- | ---: | ---: | ---: | --- |
| 2,048 | 553.88 ms | **15.43 ms** | 14.92 ms | First 32 lanes vs Level 1 ngspice |
| 32,768 | 502.70 ms | **36.68 ms** | 29.56 ms | Repeated trajectories only |

First call includes simulator construction and the first simulation. Kernel and driver compilation caches may be warm. Warm medians cover five complete calls, including transfers and validation of outputs but excluding input generation and external reference simulations. At 2 ps per step there are 6,000 steps per lane. The checked 2,048-lane batch used 24,137,177 Newton evaluations. Samples are Q, QB, BL and BR once per cycle. Comparing 1,536 samples against ngspice with a maximum 0.5 ps timestep gave 45.49 nV peak and 17.23 nV RMS error, with identical Q/QB logic at the sampling instants.

The same Level 1 workload took 539.97 ms warm on a separate AMD EPYC 7763 CPU worker with a four-vCPU quota and PoCL. The roughly 35× cross-host ratio only describes this specialized model. It does not compare GPU against CPU ngspice. Independent cells omit the coupling, sensing and model complexity of the extracted macro.

### Reproduction

Use a fresh disposable Linux worker with an NVIDIA driver, container image `nvidia/cuda:12.9.1-devel-ubuntu24.04`, Git, build-essential, m4, autoconf, automake, libtool, bison, flex, python3-venv, curl, zstd and ca-certificates. Start in a clean source checkout. The script installs packages into the activated environment, fetches pinned public sources and model files and builds locally. It does not provision a worker or manage billing.

```sh
python3 -m venv .venv
. .venv/bin/activate
bash scripts/gpu-smoke.sh
```

To include the extra, unmeasured factor-reuse variant in a new experiment, use `TEST_REUSE=1 bash scripts/gpu-smoke.sh` in a fresh checkout. All public cases use generated inputs. No private deck is needed.

## CPU model loading and replay

[CPU records](../benchmarks/cpu.json) · [bin selection protocol](bins.md)

The 2,496-device slow-corner fixture ran in 33.709 s and 7.893 s respectively with the full and selected libraries on a separate shared CPU worker. The [full verification command](bins.md) runs both and checks the model selected per device. These wall times include model reporting. Compare within this pair only. On a long transient, model loading can be a small fraction of time.

A second experiment used a small 21 ns diagnostic on a real RC-extracted 128 × 16 ROM, a synthetic pattern, one read, TT 27 °C, 1,236 FETs, 5,211 resistors and 2,329 capacitors. We alternated fresh processes in original, selected, selected, original order. The first series yielded 23.73 vs 12.84 s median. A separate `voltroll.profile --pairs 2` series on the same input yielded 28.67 vs 14.98 s plus one 0.21 s selection probe. All eight plots agreed exactly across 7,635 vectors and 240 points, including time, and all 16 printed measures agreed. Process medians exclude the separate selection probe and cross-run hash comparison. Load varied on this four-vCPU worker.

The second series had 10,107 equations, 584 transient iterations and four rejected timepoints per run. Factorization alone occupied 57–64% of reported transient time. Stamping and loading occupied about 27–31%. Replacing just the factorization with an instantaneous operation would still leave at least 35% of that transient, plus front-end work. Measure the same breakdown on an actual SRAM before sizing hardware.

The private adapter also reran the short ROM through generation, both layout checks, antenna, LVS, RC extraction and the selected transient. All 16 recorded values and the verdict agreed with a fresh control. With [experimental CPU factor reuse](refine.md) added, the design verdict still agreed, but four printed values changed by up to about 10⁻¹³ V. The exact replay checker correctly flagged that experiment. Do not multiply speed ratios across experiments.

### Archived 4 × 2 SRAM check

An archived small V2 layout provided an independent SRAM check using real Magic RC extraction. A 4 ns synthetic write/read diagnostic at 1.8 V, SS 125 °C included 178 transistors, 667 resistors, 716 capacitors and one independent gate offset per transistor with σ = 20 mV. In a single pair the full library took 25.43 s and selected models took 15.19 s plus a 0.32 s probe. Both runs had 1,849 equations, 7,777 transient iterations, 370 accepted points and 45 rejected points. The full binary plots matched across 552,410 FP64 values and all four sampled rails agreed. Two other attempts at longer stimuli reached their stock-process diagnostic timeouts. No completed timing comparison is available for those cases.

The shared machine, short stimulus and substantial initialization cost make this an accuracy check. The V3 16 × 16 layout, full write masks, peripheral logic and complete PVT/MC histories remain untested.

## Worker sizing and tool inventory

These are starting estimates for testing, separate from the machines used above. Begin with the CPU path. Do not reserve a GPU fleet on the basis of the isolated-cell times.

| Stage | Reference path | Practical action |
| --- | --- | --- |
| Compilation | Python, gdspy, KLayout database API, NumPy | Keep the original compiler. Record effective GDS and schematic content for deterministic reuse. |
| Layout and connectivity | Magic full DRC, antenna, extraction for LVS, Netgen comparison, KLayout SKY130A MR DRC | Run independent checks concurrently. The [GPU geometry tool](geometry.md) only preflights one spacing predicate. |
| Parasitics | Magic flatten, extract, extresist and ext2spice | Keep the full RC network. [Star-mesh, KPEX, FasterCap, OpenRCX and GPU research](pex.md) have distinct accuracy and coverage tradeoffs. |
| Read stability | DC N-curve SVNM, ngspice or Xyce | This is a SPICE sweep. Compare every printed grid point. Keep it separate from long transient times. |
| PVT, mismatch, energy and timing | SKY130A combined BSIM4 library, ngspice 47 Gear/KLU, Xyce 7.10 and optional MPI | Start with model selection, bounded independent jobs, one thread per solver and a fresh control. Validate Xyce device temperature before comparing hot/cold runs. |
| Digital integration | Liberty parsing and transient characterization points, Yosys, OpenROAD placement and routing | Keep digital and electrical checks intact. Overlap independent jobs. |

* For a 22-job SRAM wave, try 32–48 high-clock vCPUs, 64 GiB memory and 100 GB scratch as a starting point. Measure peak resident memory and reserve headroom for extraction. Start smaller for diagnostics. Try two threads per ngspice process only if cores are available.
* For a 72-way ROM reproduction, allow about 96 vCPUs and 96–128 GiB memory. Verify chunking against continuous history. A warm exact cache hit only measures repeated work.
* For GPU research, use one FP64-capable device and sufficient host RAM. Group independent parameter sets with the same topology. Profile device evaluation, matrix assembly, refactorization, transfers and convergence separately. A future device-resident BSIM4 engine would need the exact model revision, adaptive histories and independent step rejection per trajectory. See the [upstream project review](alternatives.md).
* Compare medians and tail latency on a quiet worker. Count nonzero exits, missing samples, rejected solves, retries and timeouts explicitly. Report fully completed grades per hour separately from early rejection rates. An elapsed timer near a deadline does not establish completion.
