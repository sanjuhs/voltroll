# GPU scaling sweep

This benchmark runs six synthetic experiments sequentially on one CUDA worker. The main sweep compares batches of independent Level 1 SRAM trajectories. A million lanes represent a million separate cells with independent threshold offsets and the same stimulus program. They have no shared bit lines, peripheral circuits or extracted macro parasitics. The other sweeps exercise selected layout, routing and connectivity computations. None issues a grade.

## Run on an existing worker

Use a Linux source checkout with the dependencies from [gpu-suite.sh](../scripts/gpu-suite.sh), including CuPy with NVRTC, NumPy, SciPy, KLayout, PyOpenCL and an FP64 CPU implementation such as PoCL. CUDA uses visible device 0. Put a KLU-enabled ngspice 47 on `PATH` for the independent measurements. The script itself installs nothing, provisions nothing and reads no private circuits.

```sh
PYTHONPATH=. timeout -k 5s 345s python scripts/gpu-scale.py > scale.jsonl
```

A completed run exits zero and ends with a `finish` record. Each line is flushed as soon as that batch passes its checks. A mismatch, nonconverged trajectory, required backend failure or timeout causes nonzero exit. Treat partial output as incomplete. The default 315-second soft budget is checked between evaluations. The external timeout bounds a stalled evaluation as well. Package installation and building ngspice are separate from this run.

PoCL is capped at four workers or fewer if restricted by CPU affinity or a lower `POCL_MAX_PTHREAD_COUNT`. The process sets OpenMP and common BLAS thread limits to one. Run it on an otherwise idle host. These are short engineering samples, so repeat on the target machine before estimating cost or throughput.

For a short check or a larger SRAM-only run, choose one of the following commands.

```sh
PYTHONPATH=. python scripts/gpu-scale.py --cases sram --max-power 10 --repeats 2
PYTHONPATH=. timeout -k 5s 345s python scripts/gpu-scale.py --cases sram --max-power 21
```

## Interpreting the SRAM records

The default powers are 0 through 20 inclusive, from one lane to 1,048,576 lanes. The optional upper limit is 21. Generate a separate deterministic input for each lane count N using NumPy seed 130 + N. Each transistor has a normally distributed threshold-magnitude offset with 20 mV standard deviation. A lane executes 12 continuous cycles with 500 steps per cycle and records Q, QB, BL and BR at 650 ps into each cycle.

All checks examine all 48 recorded voltages for each selected lane. Internal states between recording instants are excluded.

| Check | Coverage and acceptance |
| --- | --- |
| CUDA convergence | All lanes must converge at every step and return finite samples. |
| CUDA repeatability | Every lane of every timed repeat must equal the first CUDA result exactly. |
| CPU agreement | The same Level 1 equations run on PoCL. Check every lane through 4,096 lanes. Above that, check 1,024 evenly spaced lanes including the first and last. Absolute and relative voltage tolerances are both 10⁻¹⁰. Q and QB must agree at the 0.9 V decision threshold. |
| Independent ngspice | If an executable is found, compare one lane per size, at the middle index of the selected CPU subset. Require absolute error at most 100 µV and the same Q/QB decisions. Pass `--ngspice /path/to/ngspice` to require a specific executable or `--ngspice ''` to disable this check explicitly. |

`sram_start` reports first calls with one zero-offset lane after simulator construction. Program compilation caches may already be populated. For each size, `cuda_first_ms` includes any resizing. `cuda_ms` is the median of three subsequent calls by default, including transfers, host checks and synchronization. `kernel_ms` uses CUDA events. `newton` counts residual evaluations on the last full CUDA call. Timing excludes input generation, cross-run comparisons and independent ngspice solves.

**Read `cpu_lanes` before comparing times.** `cpu_ms` covers only those lanes, following one warm-up call. For matched batches, the runner takes the median of the requested repeats and reports CPU time divided by CUDA time as `speedup`. For sampled CPU batches it records one timed CPU call and leaves `speedup` null. `cuda_lanes_per_s` always describes the full CUDA batch. Increase `--full-cpu` or change `--sample` to tune the reference budget. The largest default CUDA call returns about 384 MiB of samples, and the script temporarily retains two full host arrays to check repeatability.

## Other cases

All non-SRAM experiments check full outputs against CPU controls. Use `--cases geometry antenna hpwl pex lvs` to run these separately. Times are milliseconds. Transfers and host outputs are included.

| Case | Workload and checks |
| --- | --- |
| [Geometry](geometry.md) | 256, 16,384 and 262,144 rectangles. Check counts and first witnesses against NumPy. Also compare known counts with the native KLayout isolation check on specially separated facing edges. |
| Antenna | 1,024 to 262,144 starting nets over six stages. Verify each component's gate area, conductor area and status exactly. Grouping runs first on the host. |
| [HPWL](hpwl.md) | 16 placements with 256, 4,096 or 65,536 nets. All integer spans must match. Connectivity upload is timed separately. |
| PEX | Generated decks with 8, 128 and 1,024 stars include parsing and reassembly. Check node names, endpoints and all reduced passives at 10⁻¹³ relative tolerance. Separate `pex_stars` rows measure only six-arm transforms with 1,024 to 262,144 stars. |
| LVS | Compare every sorted device and net colour after six refinement rounds over parsed MOS graphs with 256, 4,096 and 32,768 cells. The CPU signature must also distinguish a rewired gate. Equal signatures alone cannot prove LVS. |

Geometry and HPWL retain their standalone protocol of one CPU reference and one first plus five further CUDA calls. Antenna, PEX and LVS use one untimed check followed by `--repeats` paired trials, alternating which backend runs first. An antenna trial includes CUDA input upload and allocations. An LVS trial includes host sorting. For overall rollout latency, include tool loading, generation, physical checks, model evaluation and all required signoff runs separately.

## Measured sweep

[Full observations](../benchmarks/gpu-scale.json) · [Runner revision](https://github.com/sanjuhs/voltroll/tree/c19b0b7f760ba1dfadc640a0b7f5cab8026e06a2)

One NVIDIA A100 SXM4 80 GB ran the six groups in 36.17 seconds, including CPU comparisons. This covers the scale group of the runner. A separate matrix experiment on the same job stopped because the library rejected an unsupported matching option. Its independent follow-up is described in [the batch report](gpu-batch.md).

![Median latency by batch size on the same A100 host](scale.png)

| Independent cells | CUDA call | CUDA kernel | Cells per second |
|---:|---:|---:|---:|
| 1 | 15.06 ms | 14.86 ms | 66 |
| 4,096 | 15.79 ms | 14.93 ms | 259,365 |
| 16,384 | 26.67 ms | 23.72 ms | 614,429 |
| 65,536 | 58.42 ms | 43.61 ms | 1,121,832 |
| 262,144 | 209.62 ms | 156.61 ms | 1,250,573 |
| 1,048,576 | 844.22 ms | 615.85 ms | 1,242,063 |

Every three-repeat CUDA series gave identical stored samples. Across all 21 batch sizes, 16,383 CPU control lanes matched exactly and 21 ngspice Level 1 checks agreed on sampled logic. Their largest sampled voltage error was 44.63 nV. At 4,096 lanes the CPU median was 727.87 ms, for 46.09× in this sweep. A separate [five-repeat run](gpu-suite.md) found 46.60×. The million-lane result measures throughput after warm-up. It has no full-sized CPU timing, no coupled wires, and no SKY130 BSIM4 model.

For the largest geometry case, a warm CUDA query took 2.15 ms after 88.94 ms of CPU indexing for 262,144 rectangles. A KLayout isolated spacing query on the constructed pairs took 2,590 ms. The 58,764 pair count agreed. Neither measurement includes a full DRC ruleset. At the largest PEX size the complete operation took 164 ms on CUDA vs 167 ms on CPU, even though the isolated star transform ran 4.7× faster. The distinction between calculation and complete operation matters to rollout latency.

Use a fresh [CUDA worker](benchmarks.md#reproduction) and run `bash scripts/gpu-large.sh` for the scale experiment and the separate checked linear-system benchmark. To rerun only the linear-system benchmark on a fresh worker, set `BATCH_ONLY=1`. The standalone scale command above avoids the matrix capture entirely. To regenerate the figure from the recorded measurements, install Matplotlib and run `python scripts/plot_scale.py`.
