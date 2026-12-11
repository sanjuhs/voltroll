"""Fold exact ideal offset sources out of a real transient Newton system.

Private experiments only. The input is an assembled CSC matrix, not a netlist.
See docs/constraints.md for the signs, supported patterns and validation.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import struct
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix, isspmatrix_csc
from scipy.sparse.linalg import splu


def _check(a):
    if not isspmatrix_csc(a) or a.shape[0] != a.shape[1] or a.dtype != np.float64:
        raise ValueError("expected a square scipy.sparse.csc_matrix in float64")
    if not a.has_canonical_format or not np.isfinite(a.data).all():
        raise ValueError("expected sorted, duplicate-free, finite CSC data")


def _vector(v, n):
    v = np.asarray(v)
    if v.shape != (n,) or v.dtype != np.float64 or not np.isfinite(v).all():
        raise ValueError("expected a finite float64 vector of the correct length")
    return v


def find_pairs(a):
    """Identify independent (positive node, negative node, branch) triples.

    Use mathematical structure only. Reject any nonzero terms outside an
    exact two-terminal incidence stamp, including controlled current loads.
    """
    _check(a)
    rows = a.tocsr()
    used, removed, triples = set(), set(), []
    for k in np.flatnonzero(np.diff(a.indptr) == 2):
        start, end = a.indptr[k : k + 2]
        col = a.data[start:end]
        if not (abs(col[0]) == 1 and col[0] == -col[1]):
            continue
        i, j = a.indices[start:end]
        if col[0] < 0:
            i, j = j, i
        if k in (i, j) or k in used or j in used or i in removed:
            continue
        start, end = rows.indptr[k : k + 2]
        if end - start != 2 or rows[k, i] != 1 or rows[k, j] != -1:
            continue
        triples.append((i, j, k))
        used.update((i, j, k))
        removed.update((j, k))
    return triples


def backward_error(a, b, x):
    """Componentwise backward error of the full system, including constraints."""
    with np.errstate(over="raise", invalid="raise"):
        scale = abs(a) @ np.abs(x) + np.abs(b)
        residual = np.abs(a @ x - b)
    if not (np.isfinite(scale).all() and np.isfinite(residual).all()):
        raise ArithmeticError("non-finite residual or scale")
    return float(np.max(residual / np.maximum(scale, np.finfo(float).tiny)))


class ConstraintPlan:
    """Reuse a sparse assembly schedule across independent fixed-pattern solves."""

    def __init__(self, a, triples=None, backend="numpy"):
        _check(a)
        self.n = a.shape[0]
        triples = np.asarray(find_pairs(a) if triples is None else triples)
        if (
            triples.ndim != 2
            or triples.shape[1] != 3
            or not triples.size
            or triples.dtype.kind not in "iu"
            or triples.min() < 0
            or triples.max() >= self.n
        ):
            raise ValueError(
                "need valid non-ground (positive, negative, branch) triples"
            )
        self.p, self.g, self.k = triples.astype(np.intp).T
        gone = np.r_[self.g, self.k]
        self.keep = np.setdiff1d(np.arange(self.n), gone)
        if len(np.unique(gone)) != len(gone) or np.intersect1d(gone, self.p).size:
            raise ValueError(
                "offset triples must be independent except for shared positive nodes"
            )
        self.m = len(self.keep)
        self.indptr, self.indices = a.indptr.copy(), a.indices.copy()
        r = a.indices
        c = np.repeat(np.arange(self.n), np.diff(a.indptr))
        # Check both row and column of every ideal branch. Recheck all those
        # positions on subsequent assemblies, including structural zeros.
        branch = np.zeros(self.n, dtype=bool)
        branch[self.k] = True
        self.fixed = np.flatnonzero(branch[r] | branch[c])
        self.stamp = a.data[self.fixed]
        if np.count_nonzero(self.stamp) != 4 * len(self.k) or not all(
            np.all(a[u, v] == expected)
            for u, v, expected in (
                (self.k, self.p, 1),
                (self.k, self.g, -1),
                (self.p, self.k, 1),
                (self.g, self.k, -1),
            )
        ):
            raise ValueError(
                "branch row and column must form an exact ideal source stamp"
            )

        # x = T y + d + E i, d[g] = -b[k]. T has one 1 per retained
        # or gate row. Gather T' A T in CSC order, T'(b - A d) after it.
        index = np.full(self.n, -1, dtype=np.int64)
        index[self.keep] = np.arange(self.m)
        index[self.g] = index[self.p]
        slots = np.flatnonzero(~branch[r] & ~branch[c])
        entries, target = np.unique(
            index[c[slots]] * self.m + index[r[slots]], return_inverse=True
        )
        self.nnz = len(entries)
        self.ptr = np.r_[0, np.bincount(entries // self.m, minlength=self.m).cumsum()]
        self.row = entries % self.m
        # Each contribution is a product of two elements of [A.data, b, 1].
        # A single gather kernel handles both matrix and RHS, no FP64 atomics.
        unit = a.nnz + self.n
        offset = np.full(self.n, -1, dtype=np.int64)
        offset[self.g] = self.k
        shift = np.flatnonzero((offset[c] >= 0) & ~branch[r])
        source = np.flatnonzero(~branch)
        self.parent = index[self.p]
        self.shift = (index[r[shift]], shift, offset[c[shift]])
        self.dst = np.r_[target, self.nnz + index[source], self.nnz + index[r[shift]]]
        self.lhs = np.r_[slots, a.nnz + source, shift]
        self.rhs = np.r_[
            np.full(len(slots) + len(source), unit), a.nnz + offset[c[shift]]
        ]
        self.size = self.nnz + self.m
        self.backend = backend
        self.device = "NumPy"
        if backend != "numpy":
            self.compute = (
                _CUDA(self, unit + 1)
                if backend == "cuda"
                else _OpenCL(self, backend, unit + 1)
            )
            self.device = self.compute.device
        else:
            self.compute = lambda data: np.stack(
                [
                    np.bincount(
                        self.dst, row[self.lhs] * row[self.rhs], minlength=self.size
                    )
                    for row in data
                ]
            )

    def pack(self, systems):
        """Validate and pack fixed-pattern systems into contiguous [A.data, b, 1] rows."""
        if not systems:
            raise ValueError("empty batch")
        data = np.empty((len(systems), len(self.indices) + self.n + 1))
        for out, (a, b) in zip(data, systems):
            _check(a)
            if not (
                np.array_equal(a.indptr, self.indptr)
                and np.array_equal(a.indices, self.indices)
                and np.array_equal(a.data[self.fixed], self.stamp)
            ):
                raise ValueError("CSC pattern or ideal source stamp changed")
            out[: a.nnz] = a.data
            out[a.nnz : -1] = _vector(b, self.n)
            out[-1] = 1
        return data

    def assemble_many(self, systems):
        """Independent (A,b) pairs of identical structure -> reduced CSC pairs."""
        values = self.compute(self.pack(systems))
        if not np.isfinite(values).all():
            raise ArithmeticError("non-finite reduced system")
        return [
            (
                csc_matrix((v[: self.nnz], self.row, self.ptr), shape=(self.m, self.m)),
                v[self.nnz :],
            )
            for v in values
        ]

    def _lift(self, a, b, y):
        """Reconstruct voltages and currents."""
        x = np.zeros(self.n)
        x[self.keep] = _vector(y, self.m)
        x[self.g] = x[self.p] - b[self.k]
        x[self.k] = (a @ x)[self.g] - b[self.g]
        return x

    def solve_many(self, systems, solver=None):
        """Assemble as a batch, solve and validate each Newton system."""
        reduced = self.assemble_many(systems)
        result = []
        for (a, b), (mat, rhs) in zip(systems, reduced):
            if solver is None:
                solve = splu(mat).solve
            else:

                def solve(vector, matrix=mat):
                    return solver(matrix, vector)

            x = self._lift(a, b, solve(rhs))
            err = backward_error(a, b, x)
            if err > 1e-10:
                # Tiny KCL rows can lose precision when adding gate rows
                # dominated by capacitive currents. Refine once using the
                # full residual and the same reduced factors.
                residual = b - a @ x
                correction = residual[self.keep]
                np.add.at(correction, self.parent, residual[self.g])
                dest, slots, branches = self.shift
                np.add.at(correction, dest, a.data[slots] * residual[branches])
                x += self._lift(a, residual, solve(correction))
                err = backward_error(a, b, x)
            if not np.isfinite(err) or err > 1e-10:
                raise ArithmeticError(
                    f"full system backward error {err:.3g} exceeds 1e-10"
                )
            result.append(x)
        return result


_KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void fold(__global const int *ptr, __global const int *lhs,
                   __global const int *rhs, __global const double *data,
                   int width, __global double *out) {
    size_t j = get_global_id(0), item = get_global_id(1);
    __global const double *x = data + item * width;
    double sum = 0.0;
    for (int t = ptr[j]; t < ptr[j+1]; ++t)
        sum += x[lhs[t]] * x[rhs[t]];
    out[item * get_global_size(0) + j] = sum;
}
"""


def _gather_maps(plan, width):
    if max(width, plan.size, len(plan.dst)) > np.iinfo(np.int32).max:
        raise OverflowError("gather exceeds 32-bit offsets")
    order = np.argsort(plan.dst, kind="stable")
    ptr = np.r_[0, np.bincount(plan.dst, minlength=plan.size).cumsum()]
    return tuple(
        np.ascontiguousarray(x, dtype=np.int32)
        for x in (ptr, plan.lhs[order], plan.rhs[order])
    )


_CUDA_KERNEL = r"""
extern "C" __global__ void fold(const int *ptr, const int *lhs, const int *rhs,
                                 const double *input, double *output,
                                 int width, int size, unsigned long long total) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int j = (int)(i % size);
    const double *x = input + (i / size) * width;
    double acc = 0.;
    for (int k = ptr[j]; k < ptr[j+1]; ++k)
        acc += x[lhs[k]] * x[rhs[k]];
    output[i] = acc;
}
"""


class _CUDA:
    """Keep gather schedules resident on the active CuPy CUDA device."""

    def __init__(self, plan, width):
        import cupy as cp

        self.device_id = cp.cuda.runtime.getDevice()
        props = cp.cuda.runtime.getDeviceProperties(self.device_id)
        name = props["name"]
        self.device = name.decode() if isinstance(name, bytes) else str(name)
        self.width, self.size = width, plan.size
        self.maps = tuple(
            cp.asarray(x, blocking=True) for x in _gather_maps(plan, width)
        )
        self.kernel = cp.RawKernel(_CUDA_KERNEL, "fold", options=("--fmad=false",))

    def launch(self, data, output):
        """Launch into preallocated FP64 buffers. Caller owns stream synchronization."""
        import cupy as cp

        if cp.cuda.runtime.getDevice() != self.device_id:
            raise ValueError("plan belongs to a different CUDA device")
        for buf, width in ((data, self.width), (output, self.size)):
            if (
                not isinstance(buf, cp.ndarray)
                or buf.device.id != self.device_id
                or buf.dtype != cp.float64
                or not buf.flags.c_contiguous
                or buf.ndim != 2
                or buf.shape[1] != width
                or not len(buf)
            ):
                raise ValueError("expected a nonempty contiguous FP64 CUDA batch")
        if len(data) != len(output):
            raise ValueError("different batch lengths")
        if (
            data.data.ptr < output.data.ptr + output.nbytes
            and output.data.ptr < data.data.ptr + data.nbytes
        ):
            raise ValueError("input and output must be disjoint")
        blocks = (output.size + 255) // 256
        if blocks > np.iinfo(np.int32).max:
            raise OverflowError("CUDA launch exceeds maximum grid dimension")
        self.kernel(
            (blocks,),
            (256,),
            (
                *self.maps,
                data,
                output,
                np.int32(self.width),
                np.int32(self.size),
                np.uint64(output.size),
            ),
        )

    def __call__(self, data):
        import cupy as cp

        src = cp.asarray(data)
        out = cp.empty((len(data), self.size), dtype=cp.float64)
        self.launch(src, out)
        return cp.asnumpy(out)


class _OpenCL:
    def __init__(self, plan, backend, width):
        if backend not in {"gpu", "opencl-cpu"}:
            raise ValueError("backend must be numpy, cuda, gpu or opencl-cpu")
        import pyopencl as cl

        kind = cl.device_type.GPU if backend == "gpu" else cl.device_type.CPU
        devices = [
            d
            for p in cl.get_platforms()
            for d in p.get_devices(kind)
            if "cl_khr_fp64" in d.extensions.split()
        ]
        if not devices:
            raise RuntimeError(f"no {backend} OpenCL device with cl_khr_fp64")
        self.device = devices[0].name
        self.ctx = cl.Context(devices[:1])
        self.queue = cl.CommandQueue(self.ctx)
        self.kernel = cl.Program(self.ctx, _KERNEL).build().fold
        maps = _gather_maps(plan, width)
        self.size = plan.size
        self.maps = [
            cl.Buffer(
                self.ctx,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=np.ascontiguousarray(x, dtype=np.int32),
            )
            for x in maps
        ]

    def __call__(self, data):
        import pyopencl as cl

        output = np.empty((len(data), self.size))
        src = cl.Buffer(
            self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=data
        )
        dst = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, output.nbytes)
        self.kernel(
            self.queue,
            (self.size, len(data)),
            None,
            *self.maps,
            src,
            np.int32(data.shape[1]),
            dst,
        )
        cl.enqueue_copy(self.queue, output, dst, is_blocking=True)
        return output


def _superlu(a, b):
    return splu(a).solve(b)


def native_solver(path):
    """Use a trusted VoltRoll v1 shared library. Refusal is a benchmark failure."""
    f = ctypes.CDLL(str(Path(path).resolve())).vr_solve_csc_v1
    ptr = np.ctypeslib.ndpointer
    i = ptr(np.int32, ndim=1, flags="C_CONTIGUOUS")
    d = ptr(np.float64, ndim=1, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int, ctypes.c_int, i, i, d, d, d]
    f.restype = ctypes.c_int

    def solve(a, b):
        _check(a)
        n = a.shape[0]
        _vector(b, n)
        if max(n, a.nnz) >= 2**31:
            raise OverflowError("native solver requires 32-bit CSC")
        x = np.full(n, np.nan)
        if (
            f(
                n,
                a.nnz,
                np.ascontiguousarray(a.indptr, np.int32),
                np.ascontiguousarray(a.indices, np.int32),
                np.ascontiguousarray(a.data),
                np.ascontiguousarray(b),
                x,
            )
            != 1
        ):
            raise ArithmeticError("native solver declined or failed")
        return _vector(x, n)

    return solve


def read_capture(path):
    """Read the Linux little-endian MNA1 format from scripts/capture-mna.c."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != b"MNA1":
        raise ValueError("bad MNA1 header")
    n, nz = struct.unpack_from("<ii", raw, 4)
    if n < 1 or nz < 1 or len(raw) != 16 + 12 * (n + nz):
        raise ValueError("bad MNA1 length")
    p = np.frombuffer(raw, "<i4", n + 1, 12)
    r = np.frombuffer(raw, "<i4", nz, 16 + 4 * n)
    v = np.frombuffer(raw, "<f8", nz, 16 + 4 * (n + nz))
    b = np.frombuffer(raw, "<f8", n, len(raw) - 8 * n)
    if (
        p[0] != 0
        or p[-1] != nz
        or (p[1:] < p[:-1]).any()
        or r.min() < 0
        or r.max() >= n
    ):
        raise ValueError("invalid MNA1 CSC offsets")
    a = csc_matrix((v, r, p), shape=(n, n), copy=True)
    _check(a)
    return a, _vector(b.copy(), n)


def benchmark(systems, repeats=5, backend="numpy", solver=None):
    """Compare against original full SciPy SuperLU in alternating order."""
    if repeats < 1:
        raise ValueError("positive repeats required")
    t0 = time.perf_counter()
    plan = ConstraintPlan(systems[0][0], backend=backend)
    setup_s = time.perf_counter() - t0
    methods = {
        "full": lambda: [_superlu(a, b) for a, b in systems],
        "folded": lambda: plan.solve_many(systems, solver),
    }
    times = {k: [] for k in methods}
    max_delta = max_err = 0.0
    for i in range(repeats + 1):
        values = {}
        for name in list(methods)[:: (-1 if i % 2 else 1)]:
            t0 = time.perf_counter()
            values[name] = methods[name]()
            if i:
                times[name].append(time.perf_counter() - t0)
        for (a, b), x, ref in zip(systems, values["folded"], values["full"]):
            np.testing.assert_allclose(x, ref, rtol=1e-8, atol=1e-11)
            max_delta = max(max_delta, float(np.max(np.abs(x - ref))))
            max_err = max(max_err, backward_error(a, b, x))
    return {
        "backend": backend,
        "device": plan.device,
        "setup_s": setup_s,
        "batch": len(systems),
        "full_n": plan.n,
        "folded_n": plan.m,
        "constraints": len(plan.k),
        "full_nnz": systems[0][0].nnz,
        "folded_nnz": plan.nnz,
        "folded_solver": "native" if solver else "SuperLU",
        "max_abs_delta": max_delta,
        "max_backward_error": max_err,
        "repeats": repeats,
        "median_ms": {k: float(np.median(t) * 1000) for k, t in times.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument(
        "--backend", choices=["numpy", "cuda", "gpu", "opencl-cpu"], default="numpy"
    )
    parser.add_argument(
        "--solver", type=Path, help="trusted native v1 solver for folded systems"
    )
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    systems = [read_capture(p) for p in args.captures]
    print(
        json.dumps(
            benchmark(
                systems,
                args.repeats,
                args.backend,
                native_solver(args.solver) if args.solver else None,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
