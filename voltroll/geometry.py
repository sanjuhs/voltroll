"""Advisory Manhattan spacing queries for GDS. Never authorizes a grade."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TILE = 16
_MAX = 2**31 - 1

# Each thread visits disjoint subtrees in ascending leaf order. After finishing
# a node, ascend through right-child links and advance to the next sibling.
# No stack, atomics, N by N allocation, or duplication of long wires.
_KERNEL = r"""
inline int near_box(long4 a, int4 raw, long gap) {
    if (raw.x > raw.z) return 0; // unpopulated tree branch
    long4 b = convert_long4(raw);
    long dx = max(0L, max(a.x - b.z, b.x - a.z));
    long dy = max(0L, max(a.y - b.w, b.y - a.w));
    // Short-circuit before multiplying. Two squares of (INT_MAX-1) fit long.
    return dx < gap && dy < gap && dx*dx + dy*dy < gap*gap;
}
__kernel void spacing(__global const int4 *boxes, __global const int *owner,
                      __global const int4 *tree, int base, int n, long gap,
                      __global int2 *out) {
    int i = get_global_id(0);
    long4 a = convert_long4(boxes[i]);
    int hits = 0, first = n;
    int node = 1;
    while (node) {
        if (near_box(a, tree[node], gap)) {
            if (node < base) {
                node *= 2;
                continue;
            }
            int begin = (node - base) * TILE;
            int end = begin + min(TILE, n - begin);
            for (int j = max(i + 1, begin); j < end; ++j) {
                if (owner[i] != owner[j] && near_box(a, boxes[j], gap)) {
                    ++hits;
                    first = min(first, j);
                }
            }
        }
        while (node & 1) node >>= 1;
        if (node) ++node;
    }
    out[i] = (int2)(hits, first);
}
"""


@dataclass
class Index:
    boxes: np.ndarray  # [left, bottom, right, top] in DBU
    owner: np.ndarray  # same polygon after union
    tree: np.ndarray  # binary bounding volume hierarchy, root 1

    @classmethod
    def build(cls, boxes, owner):
        """Pack rectangles into sort-tile-recursive leaves of up to 16."""
        raw = np.asarray(boxes)
        ids = np.asarray(owner)
        n = len(raw)
        if not 1 <= n <= _MAX or raw.shape != (n, 4) or ids.shape != (n,):
            raise ValueError(
                "Need nonempty rectangles and one component ID per rectangle"
            )
        for array in (raw, ids):
            if (
                array.dtype.kind not in "iu"
                or int(array.min()) < -(2**31)
                or int(array.max()) > _MAX
            ):
                raise ValueError("Coordinates and component IDs must fit signed int32")
        if np.any(raw[:, 2:] <= raw[:, :2]):
            raise ValueError("Degenerate or inverted rectangle")
        coords = raw.astype(np.int64, copy=False)
        centers2 = coords[:, :2] + coords[:, 2:]
        leaves = (n + _TILE - 1) // _TILE
        strip = math.ceil(math.sqrt(leaves)) * _TILE
        x_order = np.argsort(centers2[:, 0], kind="stable")
        order = x_order[np.lexsort((centers2[x_order, 1], np.arange(n) // strip))]
        b = np.ascontiguousarray(raw[order], dtype=np.int32)
        base = 1 << (leaves - 1).bit_length()
        tree = np.empty((2 * base, 4), dtype=np.int32)
        # Inverted bounds are neutral for union and prune unused subtrees.
        tree[:, :] = (_MAX, _MAX, -(2**31), -(2**31))
        starts = np.arange(0, n, _TILE)
        tree[base : base + leaves, :2] = np.minimum.reduceat(b[:, :2], starts)
        tree[base : base + leaves, 2:] = np.maximum.reduceat(b[:, 2:], starts)
        level = base
        while level > 1:
            left, right = tree[level : 2 * level : 2], tree[level + 1 : 2 * level : 2]
            tree[level // 2 : level, :2] = np.minimum(left[:, :2], right[:, :2])
            tree[level // 2 : level, 2:] = np.maximum(left[:, 2:], right[:, 2:])
            level //= 2
        return cls(b, np.ascontiguousarray(ids[order], dtype=np.int32), tree)


def _check_gap(gap):
    if not isinstance(gap, int) or isinstance(gap, bool) or not 1 <= gap <= _MAX:
        raise ValueError("Spacing must be a positive signed int32 number of DBU")


def cpu_query(index: Index, gap: int):
    """CPU reference. Traverse one tile at a time, vectorize exact leaf tests."""
    _check_gap(gap)
    base = len(index.tree) // 2
    n = len(index.boxes)
    tree = index.tree.tolist()
    b = index.boxes.astype(np.int64)
    result = np.zeros((n, 2), dtype=np.int32)
    result[:, 1] = n
    for start in range(0, n, _TILE):
        lo_x, lo_y, hi_x, hi_y = tree[base + start // _TILE]
        i = np.arange(start, min(start + _TILE, n))[:, None]
        stack = [1]
        while stack:
            node = stack.pop()
            x0, y0, x1, y1 = tree[node]
            if (
                x0 > x1
                or x0 - hi_x >= gap
                or y0 - hi_y >= gap
                or lo_x - x1 >= gap
                or lo_y - y1 >= gap
            ):
                continue
            if node < base:
                stack.extend((2 * node, 2 * node + 1))
                continue
            begin = (node - base) * _TILE
            if begin < start or begin >= n:
                continue
            j = np.arange(begin, min(begin + _TILE, n))
            delta = np.maximum(b[i, :2] - b[j, 2:], b[j, :2] - b[i, 2:])
            delta = np.clip(delta, 0, gap)
            close = np.sum(delta * delta, axis=-1) < gap * gap
            hit = close & (i < j) & (index.owner[i] != index.owner[j])
            rows = result[start : start + _TILE]
            rows[:, 0] += hit.sum(axis=1).astype(np.int32)
            rows[:, 1] = np.minimum(rows[:, 1], np.where(hit, j, n).min(axis=1))
    return result


# CUDA starts at the query's own leaf. Earlier leaves have no j > i.
# After each finished subtree, skip the trailing right-child bits, then
# advance to the next right sibling. The largest possible node is < 2**28.
_CUDA = r"""
__device__ __forceinline__
bool close_boxes(int4 a, int4 b, unsigned gap) {
    if (b.x > b.z) return false;
    // Compare signed coordinates before subtracting. Positive differences
    // fit uint32, including INT_MAX - INT_MIN.
    unsigned dx = a.x > b.z ? unsigned(a.x) - unsigned(b.z)
                : b.x > a.z ? unsigned(b.x) - unsigned(a.z) : 0u;
    unsigned dy = a.y > b.w ? unsigned(a.y) - unsigned(b.w)
                : b.y > a.w ? unsigned(b.y) - unsigned(a.w) : 0u;
    if (dx >= gap || dy >= gap) return false;
    return 1ull*dx*dx + 1ull*dy*dy < 1ull*gap*gap;
}

extern "C" __global__
void spacing_cuda(const int4 *__restrict__ boxes, const int *__restrict__ owners,
                  const int4 *__restrict__ tree, int base, int n, unsigned gap,
                  int2 *__restrict__ out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const int4 a = boxes[i];
    const int owner = owners[i];
    int hits = 0, first = n;
    int node = base + i / TILE;
    while (node) {
        if (close_boxes(a, tree[node], gap)) {
            if (node < base) {
                node *= 2;
                continue;
            }
            int begin = (node - base) * TILE;
            int end = begin + min(TILE, n - begin);
            for (int j = max(i + 1, begin); j < end; ++j) {
                if (owner != owners[j] && close_boxes(a, boxes[j], gap)) {
                    ++hits;
                    first = min(first, j);
                }
            }
        }
        node >>= __ffs(~node) - 1;
        if (node) ++node;
    }
    out[i] = make_int2(hits, first);
}
"""


class CUDAQuery:
    """CUDA-only spacing with explicit transfers and a synchronous host result."""

    def __init__(self, device_index=0):
        import cupy as cp

        if not 0 <= device_index < cp.cuda.runtime.getDeviceCount():
            raise ValueError(f"No CUDA device with index {device_index}")
        self.device = cp.cuda.Device(device_index)
        with self.device:
            name = cp.cuda.runtime.getDeviceProperties(device_index)["name"]
            self.name = name.decode() if isinstance(name, bytes) else str(name)
            self.kernel = cp.RawKernel(
                _CUDA, "spacing_cuda", options=(f"-DTILE={_TILE}",)
            )
            self.kernel.compile()

    def __call__(self, index: Index, gap: int):
        import cupy as cp

        _check_gap(gap)
        n = len(index.boxes)
        with self.device:
            inputs = tuple(
                cp.asarray(a) for a in (index.boxes, index.owner, index.tree)
            )
            out = cp.empty((n, 2), dtype=cp.int32)
            self.kernel(
                ((n + 127) // 128,),
                (128,),
                (
                    *inputs,
                    np.int32(len(index.tree) // 2),
                    np.int32(n),
                    np.uint32(gap),
                    out,
                ),
            )
            return out.get()


class OpenCLQuery:
    """Reuse one device and compiled program across independent GDS jobs."""

    def __init__(self, backend="gpu", device_index=0):
        import pyopencl as cl

        kind = {"gpu": cl.device_type.GPU, "opencl-cpu": cl.device_type.CPU}[backend]
        devices = [d for p in cl.get_platforms() for d in p.get_devices(kind)]
        if not 0 <= device_index < len(devices):
            raise ValueError(f"No {backend} device with index {device_index}")
        device = devices[device_index]
        self.name = device.name.strip()
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(self.ctx)
        self.kernel = (
            cl.Program(self.ctx, _KERNEL).build(options=[f"-DTILE={_TILE}"]).spacing
        )

    def __call__(self, index: Index, gap: int):
        import pyopencl as cl

        _check_gap(gap)
        n = len(index.boxes)
        flags = cl.mem_flags
        inputs = [
            cl.Buffer(self.ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=a)
            for a in (index.boxes, index.owner, index.tree)
        ]
        result = np.empty((n, 2), dtype=np.int32)
        out = cl.Buffer(self.ctx, flags.WRITE_ONLY, size=result.nbytes)
        self.kernel(
            self.queue,
            (n,),
            None,
            *inputs,
            np.int32(len(index.tree) // 2),
            np.int32(n),
            np.int64(gap),
            out,
        )
        cl.enqueue_copy(self.queue, result, out, is_blocking=True)
        return result


def load_layout(path: Path, layer: tuple[int, int], top: str | None = None):
    """Flatten and union one layer in KLayout's integer database grid."""
    from klayout import db

    layout = db.Layout()
    layout.read(str(path))
    if top is None:
        cells = layout.top_cells()
        if len(cells) != 1:
            raise ValueError("Specify --top for a file without exactly one top cell")
        cell = cells[0]
    else:
        cell = layout.cell(top)
        if cell is None:
            raise ValueError(f"Unknown top cell {top}")
    layer_id = layout.find_layer(*layer)
    if layer_id is None:
        raise ValueError("Requested layer/datatype is absent")
    region = db.Region(cell.begin_shapes_rec(layer_id))
    if region.is_empty():
        raise ValueError("No polygon geometry on requested layer in selected top")
    boxes, ids = [], []
    for component, polygon in enumerate(region.merged().each()):
        if not polygon.is_rectilinear():
            raise ValueError("Only Manhattan geometry is supported")
        for rect in polygon.decompose_trapezoids():
            if not rect.is_box():
                raise ValueError("Nonrectangular decomposition")
            box = rect.bbox()
            boxes.append((box.left, box.bottom, box.right, box.top))
            ids.append(component)
    return Index.build(boxes, ids), cell.name, layout.dbu


def _layer(value):
    fields = value.split("/")
    if len(fields) != 2 or not all(x.isdecimal() for x in fields):
        raise argparse.ArgumentTypeError("Use layer/datatype, for example 68/20")
    return tuple(map(int, fields))


def _report(args, path, query):
    start = time.perf_counter()
    index, top, dbu = load_layout(path, args.layer, args.top)
    built = time.perf_counter()
    rows = query(index, args.spacing_dbu)
    end = time.perf_counter()
    if args.verify and not np.array_equal(cpu_query(index, args.spacing_dbu), rows):
        raise RuntimeError("Device and CPU spacing results differ")
    checked = time.perf_counter()
    witnesses = []
    for i in np.flatnonzero(rows[:, 0])[: args.examples]:
        j = rows[i, 1]
        witnesses.append(index.boxes[[i, j]].tolist())
    return {
        "advisory_only": True,
        "check": "inter_polygon_spacing",
        "top": top,
        "layer": args.layer,
        "dbu_um": dbu,
        "spacing_dbu": args.spacing_dbu,
        "backend": args.backend,
        "device": getattr(query, "name", "NumPy"),
        "rectangles": len(rows),
        "candidate_rectangle_pairs": int(rows[:, 0].sum()),
        "examples_dbu": witnesses,
        "load_and_index_s": built - start,
        "query_with_transfers_s": end - built,
        "cpu_check_s": checked - end if args.verify else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gds", nargs="+", type=Path)
    parser.add_argument("--top")
    parser.add_argument("--layer", required=True, type=_layer)
    parser.add_argument("--spacing-dbu", required=True, type=int)
    parser.add_argument(
        "--backend", choices=["cpu", "cuda", "gpu", "opencl-cpu"], default="cpu"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument(
        "--verify", action="store_true", help="Cross-check device with CPU"
    )
    args = parser.parse_args(argv)
    if args.verify and args.backend == "cpu":
        parser.error("--verify requires a CUDA or OpenCL backend")
    if args.examples < 0:
        parser.error("--examples must be nonnegative")
    try:
        _check_gap(args.spacing_dbu)
        start = time.perf_counter()
        if args.backend == "cpu":
            query = cpu_query
        elif args.backend == "cuda":
            query = CUDAQuery(args.device)
        else:
            query = OpenCLQuery(args.backend, args.device)
        setup = time.perf_counter() - start
        for number, path in enumerate(args.gds):
            report = _report(args, path, query)
            report["input_index"] = number
            report["backend_setup_s"] = setup if number == 0 else 0.0
            print(json.dumps(report), flush=True)
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
