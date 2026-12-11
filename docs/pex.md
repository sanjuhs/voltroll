# Passive RC preflight for Magic extraction

Use this after Magic writes a flattened RC netlist. It detects disconnected ports, identifies ports linked by resistors and estimates how much the solver matrix could shrink through passive elimination. A resistor path between ports can be intentional. This is a local experiment only. Always grade with the original Magic extraction and full electrical checks.

## Run

```sh
python -m pip install '.[cuda,test]'
python -m voltroll.pex original.spice --backend cpu --verify
python -m voltroll.pex original.spice --backend cuda --verify --max-degree 4 \
  --write-reduced experiment.spice
VOLTROLL_TEST_CUDA=1 python -m pytest -q tests/test_pex.py
PYTHONPATH=. python scripts/bench_pex.py
```

The `cuda` backend uses CuPy and the current CUDA device. CUDA 12 with CuPy 13.6 is a suitable environment. CUDA and OpenCL use the same FP64 kernel source. The CUDA path disables fused multiply-add contraction and caches compiled kernels per device. For OpenCL instead, install `.[gpu,test]`, choose `--backend gpu` and set `VOLTROLL_TEST_OPENCL=gpu` for pytest. This selects the first GPU with `cl_khr_fp64`. For kernel tests on a Linux x86-64 CPU, install `.[opencl-cpu,test]` and use `opencl-cpu` instead of `gpu` in both places. The `opencl` selector accepts either device type. The default `numpy` (alias `cpu`) uses the host. The OpenCL context and program are cached across calls in one Python process. The Python API can process several trusted extractions in one session.

```python
from pathlib import Path
from voltroll.pex import reduce_pex

for path in Path("private").glob("*_rc_pex.spice"):
    reduced, counts = reduce_pex(path.read_text(), backend="cuda",
                                 verify=True, max_degree=4)
    print(counts["star_nodes_eliminated"], counts["resistors_out"])
```

The default command emits JSON counts. Use `--show-nets` only in private logs. An unused port has no explicit device, R or C terminal. The connected-port count groups ports in each resistor-only connected component. A successful command means processing completed. Netlist creation is optional, uses exclusive creation with mode 0600, and never overwrites an existing file. Keep all extractions, errors and derived files private.

## Algorithm

An internal resistor-only node has no dynamic state. For conductances `g_i = 1 / R_i`, Kirchhoff's current law at a star center gives

```text
Vcenter = sum(g_i V_i) / sum(g_i)
g_ij    = g_i g_j / sum(g_k)
R_ij    = R_i R_j sum(1 / R_k)
```

Replacing the star by these branches is a Schur complement. The transformation preserves currents at retained terminals in exact arithmetic for arbitrary terminal voltages. All subcircuit ports, ground, names ending in `!`, device terminals and **both** ends of every capacitor stay protected. The algorithm never truncates RC time constants.

* The default degree limit is two. Build two directed edges per resistor, then pair the outgoing edges at each unprotected degree-two node. One GPU work item per directed edge follows and sums successively doubled segments in ping-pong buffers. The longest chain needs at most logarithmically many rounds. Closed components remain represented so floating circuits cannot silently disappear.
* With `--max-degree 3` through `10`, the host picks one independent set of additional resistor-only centers, preferring smaller degrees. One GPU work item per center computes all pairwise equivalent resistances. A degree-`d` center introduces up to `d(d−1)/2` branches. Reducing unknowns can increase the cost of device stamping and sparse factorization.
* Parsing, topology construction, grouping parallel conductances and capacitors, and writing the resulting circuit run on the host. If any capacitor is nonpositive, capacitor merging is disabled to retain Magic's signed correction terms. The input and output retain the same device order. Passive names, order, node spelling and individual branch currents can change.

With `--verify`, device chain results are checked exactly against NumPy and star resistances to a relative tolerance of 1e−13. SciPy independently stamps the original and emitted passive matrices and checks them on retained nodes. For eliminated set E and kept set K, the targets are

```text
G' = G_KK − G_KE inv(G_EE) G_EK
C' = C_KK
```

The verifier uses diagonal scaling or a sparse solve, then recovers the conductance diagonal from zero row sums to avoid cancellation on long chains. It rejects a maximum absolute matrix error above 1e−10 times the maximum absolute entry of the respective reference matrix. This check can be expensive. The JSON includes the two maximum absolute errors in siemens and farads. The independent tests also compare complex admittance at DC and two nonzero Laplace frequencies.

## Input contract and limits

Use a trusted ASCII Magic file with a single `.subckt`, explicit ports and `.ends`. Supported syntax includes continuations, full-line comments, optional leading `.option scale=...`, positive literal resistances, literal capacitors, four-terminal SKY130 n/p FETs, two-terminal SKY130 MIM subcircuit calls with literal parameter assignments and V3 DC mismatch sources. Literal suffixes are f, p, n, u, m, k, meg, g and t, case-insensitive. Treat node names as case-insensitive and local except for protected grounds and globals. Expressions, includes, arbitrary device models, multiple subcircuits, initial conditions and extra passive parameters are rejected. Branch names beginning with `Rvoltroll_` are reserved for synthetic mesh elements. Omit this transform for branch probes, external references to internal nodes, implicit global nets or model-dependent resistors. This parser does not run a simulator.

## Differential benchmark

`scripts/bench_pex.py` runs on CUDA by default. Pass `--backend opencl-cpu` to test on PoCL or `--backend gpu` for an OpenCL GPU. The benchmark prints a single JSON record, rejects any mismatched topology, and requires relative agreement within 1e−13 on each emitted R and C value against NumPy. The first candidate call on the smallest deck includes device setup, kernel compilation or cache lookup and the full reduction. Accuracy checks, including the sparse Schur complement, run separately from timed trials.

The deterministic workload shuffles eight synthetic networks with varying chain lengths and star degrees 3 through 10, includes signed correction capacitors and has 9,822 resistors and 437 capacitors. The full batch timing includes parsing, grouping, kernel dispatch, transfers, assembly and serialization. A separate isolated test transforms 65,536 six-arm stars and includes host transfers. Both timings report medians of three warm calls per backend with alternating order. Neither includes a layout extractor or SPICE simulation. Kernels can be fast even when the overall transformation spends most of its time on the host.

## Measured diagnostic

Using MacroGen-Bench commit `84bce3bc5e8a65df26d44ac3c48421b176cee4a8`, the archived synthetic four-address ROM compiler produced a 1,236-FET design. Magic 8.3.706 flattened the GDS using the V3 extraction settings of extresist tolerance 10, resistance threshold 10 and capacitance threshold 0.05. This gave 26 ports, 3,908 nodes, 5,211 resistors and 2,329 capacitors, including one signed capacitor. PoCL on a CPU executed the OpenCL kernels. The following circuit results are CPU measurements.

| Degree limit | Nodes removed | Resistors after | Max abs. G error (S) |
| ---: | ---: | ---: | ---: |
| 2 | 0 | 5,211 | 0 |
| 4 | 82 | 5,326 | 1.78e−15 |
| 5 | 127 | 5,455 | 3.55e−15 |
| 6 | 142 | 5,506 | 3.55e−15 |
| 10 | 157 | 5,550 | 3.55e−15 |

All capacitance errors were zero. At degree 10 the electrical matrix lost 157 internal nodes while the deck gained 339 resistors. Both the original and reduced decks gave 64/64 correct bits on an 80 ns TT transient. The largest absolute difference was about 1e−10 V **at printed precision**. Both runs reported 327 data rows. Single-run shell elapsed times for ngspice were 57.82 s original and 69.51 s reduced on a shared four-vCPU quota. This experiment showed no speedup. It covers one short diagnostic, with no conclusion about complete grades, other corners or distributions of runtime.

To repeat, use a synthetic four-address stimulus with a 128×16 ROM compiler. Extract with the flattened grader sequence from `grader/true_v3.py`. Point the instantiated top at the emitted subcircuit and retain the original port order, stimulus, loads, 0.5 ns output interval, 80 ns end time and all 64 measurements. Generate the second file with degree 10 and verification as above. For both runs use ngspice 47, one thread, the combined SKY130A TT library at 27 °C, `.option klu method=gear reltol=2e-3 abstol=1e-12 vntol=1e-6` and the grader's hsa and model-check settings. Change only the included extraction between runs. Require 64 distinct finite values, enforce the V3 rail bounds and compare every sampled bit and voltage. The public test suite uses generated circuits only.

## Extraction alternatives

These are candidates for separate experiments. The sources describe different inputs and outputs, so their performance figures cannot predict the time for a V3 grade.

| Project and primary source | Where to try it | What still needs validation |
| --- | --- | --- |
| [KPEX](https://github.com/iic-jku/kpex) and the [IIC-JKU FasterCap fork](https://github.com/iic-jku/FasterCap) | Start here for a KLayout-based cross-check on a small coupling-sensitive macro. KPEX wraps Magic and FasterCap and labels its 2.5D engine as in development. [FasterCap](https://www.fastfieldsolvers.com/fastercap.htm) solves 2D and 3D capacitance with mesh refinement. | Check dielectric geometry and net mapping. Supply distributed resistance and the device network independently when using the field solver. |
| [OpenRCX](https://github.com/The-OpenROAD-Project/OpenRCX) | First choice for routed digital interconnect experiments on the F5 OpenROAD side. It uses LEF/DEF, OpenDB and calibrated corner rules to compute resistance and ground/coupling capacitance and can emit SPEF. | Validate calibration and macro pin mapping. Custom transistor internals require a separate extraction. |
| [GPU floating random walk](https://doi.org/10.7873/date.2013.336) and [DeepRWCap](https://github.com/THU-numbda/deepRWCap) | Research path for capacitance extraction. The latter supplies CUDA code and learns transition quantities to guide the walks. | Check sampling uncertainty and model error on the target dielectric stacks and geometries. Separate R and transistor extraction remains necessary. |
| [Flash-CNNCap pipeline](https://github.com/THU-numbda/flash-cnncap/tree/main/full-pipeline) and [released models](https://github.com/THU-numbda/flash-cnncap/tree/main/models) | GPU candidate for fast routed DEF capacitance estimates. TensorRT inference and CUDA reduction produce SPEF. The deployment models include Sky130HD. | Check routed-net predictions against held-out reference extractions. Sky130HD DEF coverage alone gives no assurance for custom SKY130A transistor layouts. Keep resistance extraction and compare actual downstream timing. |

For immediate latency work, retain Magic. In the Toronto T1 trace its flattened extraction took 1.54–1.77 seconds per payload and ran before the long transient jobs. Even eliminating that stage would save less than two seconds on that measured path. For larger designs, profile again before allocating GPU time to extraction.

## Check the sign of the explicit capacitor network

Use the optional screen on a trusted flat Magic subcircuit with NumPy installed. Pass only nodes held by ideal voltage sources as fixed. Node 0 is fixed implicitly.

```sh
python -m voltroll.passivity array_rc_pex.spice --fixed VPWR VGND
```

For a vector of voltage changes v the linear capacitors store quadratic energy proportional to the sum of Cᵢⱼ(vᵢ − vⱼ)². A test vector that raises just one free node by one volt has twice the energy, in joules, equal numerically to that node's capacitance diagonal in farads. The screen sums all incident terms with sign, using accurate summation and a guard of 32 units in the last place of the absolute sum. A significantly negative diagonal proves that the explicit capacitor matrix admits negative energy under that perturbation. A single negative component does not necessarily establish this. Conversely, nonnegative diagonals alone cannot establish positive semidefiniteness.

Exit code 1 indicates at least one negative diagonal. Exit code 2 means the result is inconclusive, there are no explicit capacitors, or the command failed. Inspect the JSON and any error. Exit code 0 means all explicit capacitor values were nonnegative. This read-only screen checks no MOS device charges, internal voltage constraints or source dynamics. It is a reason to inspect extraction and convergence. Never delete negative entries, clamp them to zero, or assign a physical verdict from this test. [The 32 × 32 case](cores.md) shows why the check is useful.
