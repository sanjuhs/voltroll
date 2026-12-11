"""Advisory per-stage antenna area ratios. Geometry extraction is external."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

MERGED, NO_GATE, WITHIN, EXCEEDS = range(4)
_MAX = (1 << 63) - 1


class Areas(NamedTuple):
    gate: np.ndarray
    conductor: np.ndarray
    limits: np.ndarray
    roots: np.ndarray | None


class Result(NamedTuple):
    gate: np.ndarray
    conductor: np.ndarray
    status: np.ndarray


def _integers(x, name):
    data = np.asarray(x)
    if (
        data.dtype.kind not in "iu"
        or data.size == 0
        or int(data.min()) < 0
        or int(data.max()) > _MAX
    ):
        raise ValueError(
            f"{name} must be nonempty nonnegative int64-compatible integers"
        )
    return np.array(data, dtype=np.int64, copy=True, order="C")


def _check_bound(values, factor):
    # Avoid int64 overflow in either the summation or the rational comparison.
    # The easy upper bound handles large common inputs without a Python loop.
    bound = _MAX // int(factor)
    if int(values.max()) * values.size > bound and sum(map(int, values)) > bound:
        raise ValueError("area sum times ratio factor exceeds signed int64")


def _compile_merges(merges, stages, nets):
    if merges is None:
        return None
    edges = np.asarray(merges)
    if edges.size == 0 and edges.shape in ((0,), (0, 3)):
        return None
    edges = _integers(edges, "merges")
    if edges.ndim != 2 or edges.shape[1] != 3:
        raise ValueError("merges must have rows (stage, left, right)")
    if edges[:, 0].max() >= stages or edges[:, 1:].max() >= nets:
        raise ValueError("merge index out of range")

    # Link higher root to lower root. The representative is independent of
    # edge order, and gates on already joined nets are counted only once.
    parents = np.arange(nets, dtype=np.int32)
    roots = np.empty((stages, nets), dtype=np.int32)

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for stage in range(stages):
        for left, right in edges[edges[:, 0] == stage, 1:]:
            first, second = root(left), root(right)
            parents[max(first, second)] = min(first, second)
        while True:
            compressed = parents[parents]
            if np.array_equal(compressed, parents):
                break
            parents = compressed
        roots[stage] = parents
    return roots


def prepare(gate, conductor, limits, merges=None) -> Areas:
    """Build a validated immutable input snapshot.

    gate[N] and conductor[S,N] are disjoint integer areas in the same unit.
    limits[S,2] stores positive numerator and denominator. Each optional
    (stage, net1, net2) edge joins components at that stage and all later ones.
    """
    g = _integers(gate, "gate")
    a = _integers(conductor, "conductor")
    r = _integers(limits, "limits")
    if g.ndim != 1 or a.ndim != 2 or a.shape[1] != g.size or a.size >= 2**31:
        raise ValueError("expected gate[N], conductor[S,N], fewer than 2^31 cells")
    if r.shape != (a.shape[0], 2) or not r.all():
        raise ValueError("limits must be S positive (numerator, denominator) pairs")
    _check_bound(g, r[:, 0].max())
    for row, denom in zip(a, r[:, 1]):
        _check_bound(row, denom)
    plan = Areas(g, a, r, _compile_merges(merges, *a.shape))
    for field in plan:
        if field is not None:
            field.setflags(write=False)
    return plan


def cpu(plan: Areas) -> Result:
    """Reference evaluation. Each component's result sits at its smallest ID."""
    shape = plan.conductor.shape
    if plan.roots is None:
        gate = np.broadcast_to(plan.gate, shape).copy()
        area = plan.conductor.copy()
    else:
        gate = np.zeros(shape, dtype=np.int64)
        area = np.zeros_like(gate)
        for i, owners in enumerate(plan.roots):
            np.add.at(gate[i], owners, plan.gate)
            np.add.at(area[i], owners, plan.conductor[i])
    exceeds = area * plan.limits[:, 1:2] > gate * plan.limits[:, 0:1]
    status = np.full(shape, WITHIN, dtype=np.uint8)
    status[exceeds] = EXCEEDS
    status[gate == 0] = NO_GATE
    if plan.roots is not None:
        status[plan.roots != np.arange(shape[1], dtype=np.int32)] = MERGED
    return Result(gate, area, status)


_CUDA = r"""
typedef unsigned long long U;
extern "C" __global__ void gather_areas(
    const U *g, const U *a, const int *owner, int n, int size,
    U *gate, U *area) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (unsigned)size) return;
    unsigned net = t % n;
    unsigned dest = t - net + owner[t];
    atomicAdd(gate + dest, g[net]);
    atomicAdd(area + dest, a[t]);
}
extern "C" __global__ void classify(
    const U *g, const U *a, const int *owner, const U *limits, int n, int size,
    int grouped, U *gate, U *area, unsigned char *status) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (unsigned)size) return;
    unsigned layer = t / n, net = t % n;
    if (!grouped) {
        gate[t] = g[net];
        area[t] = a[t];
    } else if (owner[t] != (int)net) {
        status[t] = 0;
        return;
    }
    status[t] = !gate[t] ? 1 :
        (area[t] * limits[2*layer+1] > gate[t] * limits[2*layer] ? 3 : 2);
}
"""


class CUDAQuery:
    """Resident input and output buffers. Use a single CUDA stream and device."""

    def __init__(self, plan: Areas):
        import cupy as cp

        self._g, self._a, self._r = [cp.asarray(x) for x in plan[:3]]
        self._grouped = plan.roots is not None
        self._owners = (
            cp.asarray(plan.roots) if self._grouped else cp.empty(1, dtype=cp.int32)
        )
        self._gate = cp.empty_like(self._a)
        self._area = cp.empty_like(self._a)
        self._status = cp.empty(self._a.shape, dtype=cp.uint8)
        self._gather = cp.RawKernel(_CUDA, "gather_areas")
        self._classify = cp.RawKernel(_CUDA, "classify")

    def launch(self):
        """Enqueue evaluation on the current stream, overwriting prior buffers."""
        grid = ((self._a.size + 255) // 256,)
        args = (self._g, self._a, self._owners)
        size = (np.int32(self._g.size), np.int32(self._a.size))
        if self._grouped:
            self._gate.fill(0)
            self._area.fill(0)
            self._gather(grid, (256,), args + size + (self._gate, self._area))
        self._classify(
            grid,
            (256,),
            args
            + (self._r,)
            + size
            + (np.int32(self._grouped), self._gate, self._area, self._status),
        )
        return self._status

    def run(self) -> Result:
        """Evaluate and copy all three result arrays to the CPU."""
        self.launch()
        return Result(self._gate.get(), self._area.get(), self._status.get())
