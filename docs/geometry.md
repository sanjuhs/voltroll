# Advisory geometry checks on a CPU or GPU

Use this to find examples of close polygon pairs while editing a layout. Always run the full Magic and KLayout decks, antenna and LVS for the grade. This check has no authority to accept or reject a candidate.

## Run

The CPU reference requires NumPy and the KLayout Python package. The CUDA backend uses CuPy with NVRTC and works independently of OpenCL. For example, on a CUDA 12 worker with a compatible NVIDIA driver, use

```sh
python -m pip install numpy klayout cupy-cuda12x==13.6.0
python -m voltroll.geometry a.gds b.gds --layer 68/20 --spacing-dbu 140 \
    --backend cuda --device 0 --verify --examples 2
PYTHONPATH=. python scripts/bench_geometry.py
VOLTROLL_TEST_CUDA=1 python -m pytest -q tests/test_geometry*.py
```

Choose the backend explicitly for performance measurements.

| Backend | Execution |
| --- | --- |
| `cpu` (default) | NumPy, one host process |
| `cuda` | CuPy RawKernel on an NVIDIA device |
| `gpu` | PyOpenCL on an OpenCL GPU |
| `opencl-cpu` | PyOpenCL on a CPU device such as PoCL |

An unavailable selected device raises an error. To run the OpenCL path locally on Linux x86-64, install `pyopencl pocl-binary-distribution`. The synthetic benchmark accepts `--backend opencl-cpu` to exercise the same fixtures on that device.

Use one or more GDS files with the same layer/datatype and grid. Supply `--top NAME` to select a cell in a multi-top layout. The threshold is an integer in the layout's database units (DBU). For example, 140 DBU is 0.14 µm when `dbu_um` is 0.001. Choose your threshold according to the intended check. There is no embedded process rule deck.

One JSON line per input gives candidate rectangle-pair counts, witness boxes `[left,bottom,right,top]`, the device, grid and timing. Each witness is the first match for a different rectangle in the packed array. File order determines the zero-based `input_index`. Keep outputs private, as coordinates and top names reveal layout details. Use `--examples 0` to suppress coordinates. A zero exit indicates completed execution regardless of the count. On malformed or unsupported input the batch stops with a nonzero exit. Prior lines may have been written.

The batch shares one device context and compiled program. Backend setup time appears on the first line. Query time includes buffer transfers and any deferred compilation. To check a new device or driver, use `--verify` to compare every count and first match against the CPU implementation. This adds a separate CPU timing. Python users can reuse `CUDAQuery(0)` or `OpenCLQuery("gpu")` for multiple calls on one thread.

## Scope and algorithm

KLayout reads and flattens a single GDS layer under the selected cell, unions touching or overlapping shapes, and decomposes each resulting Manhattan polygon into rectangles. Flattening and union run on the CPU. Use a memory-limited worker for hierarchically dense inputs. Isolate untrusted layouts from the grader and other submissions.

The host sorts rectangle centers into vertical strips and then horizontal tiles of up to 16 rectangles. A packed binary bounding-volume hierarchy takes linear space. One CUDA thread or OpenCL work item per rectangle traverses it without a stack. CUDA starts at the rectangle’s own leaf, since earlier leaves cannot contain a higher index. A bit scan skips completed right subtrees without a stack or global counters. The distance between a rectangle and a node's bounding box lower-bounds every distance in that subtree. Pruning is safe even for long wires or pairs straddling tile boundaries. For each pair from distinct merged polygons with `i < j`, the exact predicate is

```text
dx = max(0, left_i - right_j, left_j - right_i)
dy = max(0, bottom_i - top_j, bottom_j - top_i)
candidate = dx² + dy² < spacing²
```

OpenCL widens signed 32-bit coordinates before subtraction. CUDA compares signed coordinates, then uses unsigned 32-bit subtraction for the ordered positive difference. Even the maximum difference of 4,294,967,295 DBU fits. The kernels test each component against the spacing limit before squaring in 64-bit arithmetic. Equality is allowed. The output uses two 32-bit integers per rectangle. Time can approach quadratic for large thresholds or heavily overlapping bounding boxes.

A pair count measures decomposed rectangles, so one physical issue can produce several hits. The checker omits notches within one merged polygon, electrical net identity, shorts between touching shapes, vias, width, enclosure, shielding, and all contextual exceptions. It rejects non-Manhattan merged geometry. No result implies foundry compliance.

## Differential benchmark

`scripts/bench_geometry.py` requires CUDA by default. It writes one compact JSON record on success. A missing device, compilation failure or mismatch produces a nonzero exit. Every result row includes both a count and the index of the first close rectangle. All rows must match on every run, including the first.

First, 45 cases compare the device and NumPy implementations independently to a scalar all-pairs oracle using arbitrary-precision Python integers. These cover negative and extreme coordinates, repeated polygon IDs, long rectangles, a 3–4–5 diagonal gap, and sizes on either side of tile and launch boundaries.

Then three larger fixtures shuffle pairs of rectangles with random locations, widths, heights and horizontal gaps. Each pair has exactly one pair of parallel facing edges. A 256 DBU pitch prevents cross-pair interactions. These conditions make the known subthreshold count directly comparable with KLayout `Region.isolated_check`. Unit tests additionally cover rotations, reflection, hierarchy and GDS readback.

| Grid | Rectangles | Strict gap in DBU | Expected pairs |
| --- | ---: | ---: | ---: |
| 13 × 31 | 806 | 11 | 102 |
| 71 × 113 | 16,046 | 27 | 5,211 |
| 143 × 251 | 71,786 | 19 | 16,089 |

Setup includes device discovery and program compilation. Each fixture separately times host index construction, one native KLayout isolation query on a prebuilt region, and one NumPy reference query. `device_first_ms` measures the first device query at that size after the differential checks. `device_median_ms` takes the median of five more. Both device timings include uploads, the kernel and a synchronous result download. Input generation, GDS parsing, union and decomposition are outside these query timings. Add the appropriate preprocessing and setup costs when estimating end-to-end latency. The Python reference is a correctness check. Use the native KLayout column for a library comparison on these fixtures. Neither timing represents a full rule deck.

## Earlier CPU OpenCL scaling experiment

This synthetic layout has one pair of polygons 140 DBU apart. It yields zero candidate pairs at a strict threshold of 140 DBU and one at 141 DBU. The scaling experiment copied the decomposed geometry into disjoint tiles, shifted polygon IDs per copy and queried 141 DBU. Every row of output matched the NumPy reference.

The machine used a shared CPU with two PoCL threads, KLayout 0.30.14, PyOpenCL 2026.1.5 and PoCL 7.2. Times in milliseconds exclude GDS reading, union, decomposition and context creation. Query times include buffer transfers and any deferred compilation for each size. They measure this single spacing predicate. This table reports CPU execution only.

| Copies | Rectangles | Pairs | Index build | First OpenCL query | Next five queries, median |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,000 | 1 | 0.50 | 55.44 | 0.50 |
| 4 | 8,000 | 4 | 3.35 | 48.37 | 2.95 |
| 16 | 32,000 | 16 | 11.19 | 9.40 | 6.84 |
| 64 | 128,000 | 64 | 27.35 | 80.74 | 23.50 |

To repeat, use a fresh scratch directory and set `POCL_MAX_PTHREAD_COUNT=2` before launching Python. The first block generates `design.gds`.

```python
from klayout import db

layout = db.Layout()
layout.dbu = 0.001
cell = layout.create_cell("Tile")
layer = cell.shapes(layout.layer(68, 20))
for row in range(40):
    for col in range(40):
        x, y = col*400, row*400
        if (row, col) == (0, 1):
            x -= 40
        layer.insert(db.Box(x, y, x+220, y+180))
        if col % 4 == 0:
            layer.insert(db.Box(x, y+170, x+80, y+220))
layout.write("design.gds")
```

```python
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from voltroll.geometry import Index, OpenCLQuery, cpu_query, load_layout

query = OpenCLQuery("opencl-cpu")
base, _, _ = load_layout(Path("design.gds"), (68, 20))
pitch = base.boxes.max(axis=0)[2:] - base.boxes.min(axis=0)[:2] + 1000
for side in (1, 2, 4, 8):
    offsets = np.indices((side, side)).reshape(2, -1).T * pitch
    boxes = (base.boxes + np.tile(offsets, (1, 2))[:, None, :]).reshape(-1, 4)
    ids = base.owner + np.arange(side**2)[:, None] * (base.owner.max() + 1)
    t = perf_counter()
    index = Index.build(boxes, ids.ravel())
    pack = perf_counter() - t
    expected = cpu_query(index, 141)
    times = []
    for _ in range(6):
        t = perf_counter()
        rows = query(index, 141)
        times.append(perf_counter() - t)
        np.testing.assert_array_equal(rows, expected)
    print(len(boxes), rows[:, 0].sum(), 1000*pack, 1000*times[0], 1000*median(times[1:]))
```
