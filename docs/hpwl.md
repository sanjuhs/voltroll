# Batched digital placement scoring

Half-perimeter wire length (HPWL) estimates routing demand by the width plus the height of each net's bounding box. This experiment evaluates many cell placements sharing one netlist. It can help rank alternatives during search. It does not place cells, check legality, route nets, account for congestion or vias, or establish timing or DRC closure. It has no role in official grades.

## Try a two-placement example

Run the following Python code from a fresh scratch directory. It writes a NumPy archive. All lengths are integer database units (DBU).

```python
import numpy as np
np.savez(
    "placements.npz",
    net_offsets=[0, 2, 3],
    pin_cells=[0, 1, 1],
    pin_offsets=[[-2, 0], [3, 4], [4, 5]],
    placements=[[[0, 0], [10, 20]], [[4, 10], [4, 10]]],
)
```

With VoltRoll available to Python, run

```sh
python -m voltroll.hpwl placements.npz
python -m voltroll.hpwl placements.npz --backend cuda --device 0 --verify
```

Both commands should report total HPWL of `[39, 9]` DBU. In the first placement, the two-pin net connects (−2, 0) and (13, 24), spanning 15 + 24 DBU. The second placement has coincident cell origins and distinct pin offsets. The single-pin net contributes zero in both placements. The CUDA option needs CuPy and NVRTC, for example `cupy-cuda12x==13.6.0` on a compatible CUDA 12 worker. Verification checks every net before summing.

## Input contract

| Array | Shape | Meaning |
| --- | --- | --- |
| `placements` | B × C × 2 | X,Y coordinates of C cell origins in each of B placements |
| `net_offsets` | N + 1 | Start of each net in a flat list of P pins, followed by P |
| `pin_cells` | P | Zero-based cell index per pin |
| `pin_offsets` | P × 2 | Optional X,Y displacement relative to each pin's cell origin, default zero |

Coordinates, displacements and indices must fit signed 32-bit integers. CSR offsets start at zero and strictly increase. Each net has at least one pin. Multiple pins may reference the same cell. Supply offsets in layout orientation, with rotations and reflections already applied. Rebuild connectivity when pin offsets or cell indices change. Cells can include fixed I/O terminals if their positions are repeated across placements. Up to 2²⁹ nets fit the signed 64-bit sum even with extreme offsets.

## Reuse GPU connectivity

```python
from voltroll.hpwl import Netlist, CUDAHPWL, cpu_hpwl

with np.load("placements.npz", allow_pickle=False) as arrays:
    nets = Netlist(arrays["net_offsets"], arrays["pin_cells"], arrays.get("pin_offsets"))
    xy = arrays["placements"]
score = CUDAHPWL(nets, device_index=0)
spans = score(xy)
np.testing.assert_array_equal(spans, cpu_hpwl(nets, xy))
print(spans.sum(axis=1))
```

`score` uploads fixed connectivity once. Each call uploads the cell coordinates and returns a host array of B × N signed 64-bit spans in input net order. For each pin, the kernel widens cell coordinates before adding displacements. Up to 16 pins use one thread per net. Larger nets use a warp per net with strided loads and a shuffle reduction for the four extrema. A separate grid dimension covers placements. The NumPy reference processes one placement at a time with segmented minimum and maximum reductions.

## Synthetic benchmark

From a source checkout on a CUDA worker, run

```sh
PYTHONPATH=. python scripts/bench_hpwl.py
VOLTROLL_TEST_CUDA=1 python -m pytest -q tests/test_hpwl.py
```

The benchmark emits one JSON record only after each net in all six evaluations of each fixture agrees exactly with NumPy. It exits nonzero for a missing device or mismatch. Times are per batch. Setup covers program compilation, connectivity partitioning and upload. Both first and median timings include coordinate validation, input transfer, GPU execution and the synchronous result download. The median uses the five evaluations after the first. CPU reference time covers a single evaluation. These measurements exclude data generation, placement generation, decoding external design files, and all downstream routing and verification.

| Fixture | Placements | Cells | Nets | Pins | Degrees |
| --- | ---: | ---: | ---: | ---: | --- |
| Short | 7 | 521 | 1,031 | 4,688 | 1–8 |
| Wide | 5 | 3,079 | 509 | 81,445 | 17–300 |
| Mixed | 23 | 16,281 | 32,771 | 323,940 | Includes 1, 16, 17, 31, 32, 33, 129 and 1,025 |

The tests separately compare against unbounded Python integer arithmetic, including int32 extremes, translated placements, repeated cells, warp boundaries and reversed batches.
