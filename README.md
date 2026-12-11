# VoltRoll

VoltRoll is an experimental open-source toolkit for faster SKY130A circuit simulation and repeated verification. It includes a native GPU solver interface for ngspice 47 and Xyce 7.10, a standalone CUDA/OpenCL 6T simulator, and tools for measuring private MacroGen V3 replays. The reference path uses a complete extracted circuit and stock ngspice.

**For a fresh SKY130A transient, start with the model selection experiment.** On the short cases below, reducing the work done during model loading helped more than transferring each Newton system to a GPU. Full SRAM PVT plus Monte Carlo latency remains unmeasured with VoltRoll.

| Experiment | Reference | Trial | What was checked |
| --- | ---: | ---: | --- |
| 2,496-FET SKY130A SS, 60 ps, CPU model selection | 33.71 s | **7.89 s** | All 1,179,765 saved FP64 values identical |
| 178-FET extracted 4 × 2 SRAM SS, 4 ns, CPU model selection | 25.43 s | **15.19 s** | All 552,410 saved values identical. Longer trials timed out |
| 1,236-FET extracted ROM TT, 21 ns, CPU model selection | 23.73 s | **12.84 s** | All 1,832,400 saved values identical |
| 2,496-FET SKY130A SS, 60 ps, GPU linear solver | 13.38 s | 16.84 s | A100 slower, five residual checks triggered CPU fallback |
| 2,048 independent Level 1 SRAM cells, 12 cycles, warm | 540 ms | **15.43 ms** | CPU OpenCL and A100 CUDA on different hosts. Checked 32 lanes against Level 1 ngspice |

[Methods, timings and limits](docs/benchmarks.md) · [A100 results](benchmarks/a100.json) · [Simulator alternatives](docs/alternatives.md)

Each row is a separate experiment. The two 2,496-FET rows use different machines and output modes. The array fixture lacks macro peripherals. The isolated-cell simulator uses simplified physics. **There is no demonstrated 1,000× full-macro speedup.**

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
* [Geometry preflight](docs/geometry.md) and [passive RC reduction](docs/pex.md) are optional experiments. Existing physical checks stay authoritative.
* [Worker sizing and tool inventory](docs/benchmarks.md#worker-sizing-and-tool-inventory) cover CPU and GPU resources.

## Tests and licensing

```sh
python -m pip install -e '.[test,opencl-cpu]'
python -m pytest -q -rs
make -C native test
```

Hardware and external solver tests require their respective runtimes. Check skipped tests. See [native qualification](native/README.md) for deliberate fault injection and hardware checks. The Python wheel contains the package and GPU kernel sources. Use the checkout or source distribution for native plugins.

VoltRoll source is released under the [MIT license](LICENSE). External simulators, NVIDIA libraries, PDKs and third-party dependencies retain their own licenses.
