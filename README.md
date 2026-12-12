# VoltRoll

Open-source experiments for faster SKY130A simulation and chip verification. VoltRoll adds checked CUDA sparse solves to ngspice 47 and Xyce 7.10, runs independent 6T transients on CUDA or OpenCL, and accelerates specific layout and connectivity calculations. It also includes CPU optimizations and a private replay adapter.

**For an extracted SKY130A deck, start with CPU KLU and verified model selection.** For a large population of independent simplified cells, start with the CUDA simulator. The integrated GPU solver took longer on our complete 2,496-FET BSIM4 test. Full MacroGen V3 signoff in seconds remains unproven.

## Run the Docker verifier

On Linux amd64, build from this checkout and run the offline checks. Only the last command needs an NVIDIA GPU.

```sh
docker build -f docker/Dockerfile -t voltroll:sky130 .
docker run --rm --network none voltroll:sky130
docker run --rm --network none --gpus all voltroll:sky130 voltroll.doctor --gpu
```

The [replay guide](docs/docker.md) covers SHA-256 recovery of V3 submissions, the Toronto schedules, and paired runs with fresh or resident containers. Results include a Markdown comparison, per-stage CSV and machine-readable timings. Both the control and trial must pass with identical recorded measurements for a ratio.

[Docker validation results](docs/docker.md#measured-results) include a shortened extracted ROM replay, three SKY130A GPU corner checks and six CUDA component benchmarks. The ROM comparison measures CPU optimizations. The physical signoff tools still run on CPU.

## Results at a glance

| Workload | Control | Trial | What was verified |
|---|---:|---:|---|
| [16 × 16 extracted core](docs/cores.md), 12 operations, one mismatch vector | 51.91 s | **31.95 s** | Same pivot policy, including model preparation. All 8,886,150 saved values and 576 measurements identical. |
| [16 × 8 extracted core](docs/cores.md), single write, eight mismatch vectors | 27.39 s | **2.61 s** | Medians with a changed pivot threshold and model selection. Same written bits, sampled voltages changed by up to 0.233 mV. |
| [32 × 32 synthetic array](docs/rows.md), 6,144 FETs, 60 ps | 81.61 s | **19.48 s** | Linear-time initialization, 2,903,445 saved values identical. Requires many prescribed nodes. |
| [Six small circuit families](docs/spice-suite.md), 36 SKY130A pairs | 202.58 s | **6.685 s** | Total process and selector time. All plots identical. Model startup dominates here. |
| [2,496-FET SKY130A transient](docs/gpu-suite.md), 60 ps | 14.10 s | 16.81 s | cuDSS vs KLU, five rejected GPU solves recovered on CPU. |
| [Eight 64 × 64 SKY130A Newton systems](docs/gpu-batch.md), warm | 665.60 ms | **355.62 ms** | Grouped cuDSS vs one CPU KLU thread. Setup took another 10.11 s. Isolated solves only. |
| [4,096 independent cells](docs/gpu-suite.md), 12 cycles, warm | 778.43 ms | **16.70 ms** | Same-worker OpenCL vs CUDA, Level 1, five repeats, identical samples. |

Each row is a different experiment. The extracted cores use external drivers and omit the compiler's periphery. The single-write observations do not establish the latency of the 12-operation case. The tests cover [larger arrays up to 24,576 BSIM4 transistors](docs/lookup.md), [batches of eight actual Newton matrices](docs/gpu-batch.md) and [independent lanes up to 1,048,576](docs/gpu-scale.md).

![Independent Level 1 cell timings by batch size](docs/scale.png)

The [32 × 32 extracted layout](docs/cores.md#what-happened-at-32--32) passed physical checks. Its transient stalled at about 5.48 ps. The [capacitor audit](docs/pex.md#check-the-sign-of-the-explicit-capacitor-network) flagged 32 negative word-line diagonals. The successful synthetic 32 × 32 case above uses different wiring.

At the largest batch the A100 took **844 ms** for 1,048,576 independent trajectories. CPU controls covered 1,024 of those lanes. That throughput cannot be used to predict the latency of one coupled SRAM.

[Hardware and tool inventory](docs/benchmarks.md#worker-sizing-and-tool-inventory) · [Alternative simulators](docs/alternatives.md) · [Raw benchmark records](benchmarks) · [GPU verification results](docs/gpu-suite.md)

## Try it on Linux

Use Python 3.10+ in a virtual environment. Work from a source checkout for native builds and scripts. No MacroGen access is needed for public examples.

```sh
git clone https://github.com/sanjuhs/voltroll.git
cd voltroll
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

### 1. Run a real SKY130A BSIM4 comparison

Install the build dependencies in [the reference guide](docs/reference.md). Fetch only the pinned smoke-test PDK into an empty directory, or supply the same revision locally. These commands generate an electrical fixture and run **both** the original and specialized libraries. The control run, verification and file I/O take additional time.

```sh
umask 077
JOBS=4 scripts/build-ngspice.sh stock
export PATH="$PWD/build/ngspice-stock/bin:$PATH"
scripts/fetch-sky130.sh build/pdks
export PDK_ROOT="$PWD/build/pdks"
mkdir -p runs
python scripts/mismatch_example.py runs/array.cir --rows 26 --cols 16 --seed 42 \
  --sky130 "$PDK_ROOT/sky130A/libs.tech/combined/sky130.lib.spice"
python -m voltroll.bins runs/array.cir --out runs/array-pair
```

Use [`voltroll.profile`](docs/bins.md) on a trusted, flattened RC-PEX transient with an absolute include path. It records phase timings reported by ngspice and checks the complete saved plot, timestep grid and named measures. Use a fresh output path for each experiment.

```sh
python -m voltroll.profile "$EXTRACTED_DECK" --out runs/pex-pair --pairs 2
```

For a convergence experiment on an eligible deck, add `--klu-pivot` to `voltroll.profile`. Both control and selected libraries then use PIVREL=0.1. Compare separately with your original policy. See [accuracy and failure cases](docs/cores.md). Optional ngspice builds `rows` and `indexed` address [initialization](docs/rows.md) and [model lookup](docs/lookup.md). Keep them in separate install prefixes.

### 2. Run the GPU experiments

* **Real BSIM4.** Build [ngspice with the cuDSS hook](native/README.md) or the [Xyce hook](docs/xyce.md). Device models, transient control and sparse assembly remain on the host. The CUDA backend factors and solves eligible real Newton systems in FP64. A failed residual check returns the solve to the host. See [how to reproduce the GPU tests](docs/benchmarks.md).
* **Independent cells.** Use the following command with a CUDA 12.x toolkit including NVRTC, a compatible NVIDIA driver and ngspice 47 on PATH. It measures an isolated-cell workload with explicit capacitors and six threshold offsets per lane. It never supplies a MacroGen verdict.

```sh
python -m pip install -e '.[cuda]'
python -m voltroll.sram --backend cuda --batch 2048 --repeat 5 --check 32
```

Use `--backend gpu` with `.[gpu]` and an FP64 OpenCL driver, or `--backend opencl-cpu` with `.[opencl-cpu,test]` on Linux x86-64. To reuse device buffers across batches, create `voltroll.sram.Simulator("cuda")` once and call `run(offsets)` with an N × 6 FP64 array in volts. The output includes N × 12 × 4 samples and work counters. See the [device definitions and sample schedule](docs/reference.md).

### 3. Replay a trusted archived submission

The grade adapter requires the separate private grader on `PYTHONPATH` and its full EDA worker, PDK, task data and compiler. It executes code with worker privileges. Use an isolated, trusted environment. Keep submissions, generated decks, PDKs, logs, caches and run directories private. The smoke-test PDK is insufficient for a full grade.

```sh
umask 077
python -m voltroll grade --task-id "$TASK" --submission-dir "$SUBMISSION" \
  --work-dir runs/baseline --slots 4 --engine ngspice
python -m voltroll grade --task-id "$TASK" --submission-dir "$SUBMISSION" \
  --work-dir runs/trial --slots 4 --engine ngspice --model-bins
python -m voltroll.compare runs/baseline runs/trial
```

Read `result.json` for the design verdict and `timings.jsonl` for stage and queue times. Exit status zero from `grade` means that a verdict was produced. Check `passed` separately. [Compare](docs/compare.md) rejects cache hits and incomplete simulation records. Always check how many jobs used the experimental feature.

* [Batch scheduling and stage cache](docs/batch.md) bound solver concurrency across rollouts. `--speculative-mc` overlaps independent SRAM PVT and Monte Carlo runs. SRAM operations within one run stay sequential. ROM/ADC chunking can change state history and is disabled by default.
* [Gate-offset elimination](docs/constraints.md) preserves ideal voltage constraints algebraically. [Factor reuse](docs/refine.md) tries residual-checked corrections before another sparse factorization.
* [Geometry](docs/geometry.md), [antenna ratios](docs/antenna.md), [MOS connectivity](docs/lvs.md), [passive RC reduction and capacitor checks](docs/pex.md) and [placement scoring](docs/hpwl.md) have separate contracts. Keep Magic, KLayout, Netgen, [Yosys and OpenROAD](docs/digital.md) for their complete checks.
* The opt-in `--klu-pivot` applies only to eligible fresh ngspice transients. Review `pivot_applied` and `pivot_bypassed` and keep an independent reference. It can change measured values.
* [Worker sizing and tool inventory](docs/benchmarks.md#worker-sizing-and-tool-inventory) cover CPU and GPU resources.

## Tests and licensing

```sh
python -m pip install -e '.[test,opencl-cpu]'
python -m pytest -q -rs
make -C native test
```

Hardware and external solver tests require their respective runtimes. Check skipped tests. See [native qualification](native/README.md) for deliberate fault injection and hardware checks. The Python wheel contains the package and GPU kernel sources. Use the checkout or source distribution for native plugins.

VoltRoll source is released under the [MIT license](LICENSE). External simulators, NVIDIA libraries, PDKs and third-party dependencies retain their own licenses.
