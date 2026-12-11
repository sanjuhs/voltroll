"""Diagnostic-only RC simplification for a flattened Magic SKY130 netlist."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

_SUFFIX = {
    "": 1,
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "meg": 1e6,
    "g": 1e9,
    "t": 1e12,
}
_LITERAL = re.compile(
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(meg|[fpnumkgt]?)", re.IGNORECASE
)


def _number(token):
    m = _LITERAL.fullmatch(token)
    if not m:
        raise ValueError(f"expected a literal SPICE value, got {token!r}")
    value = float(m[1]) * _SUFFIX[m[2].lower()]
    if not math.isfinite(value):
        raise ValueError("nonfinite SPICE value")
    return value


def _statements(text):
    """Unfold continuations, keep original lines for unmodified elements."""
    current = []
    for line in text.splitlines():
        clean = line.strip()
        if not clean or clean.startswith("*"):
            continue
        if clean.startswith("+"):
            if not current:
                raise ValueError("orphan continuation")
            current.append(line)
        else:
            if current:
                yield "\n".join(current)
            current = [line]
    if current:
        yield "\n".join(current)


@dataclass
class _Passive:
    index: np.ndarray
    ends: np.ndarray
    value: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        return cls(
            np.array([x[0] for x in rows], dtype=np.intp),
            np.array([x[1:3] for x in rows], dtype=np.int32).reshape(-1, 2),
            np.array([x[3] for x in rows], dtype=np.float64),
        )


@dataclass
class Circuit:
    statements: list[str]
    names: list[str]
    ports: list[int]
    devices: set[int]
    boundary: set[int]
    resistors: _Passive
    capacitors: _Passive


def parse(text: str) -> Circuit:
    """Parse a narrow, static subset. Never evaluate expressions or follow includes."""
    names, ports, devices, boundary = {}, [], set(), set()
    resistors, capacitors = [], []
    references = set()
    top, closed = None, False
    statements = list(_statements(text))

    def node(token):
        if not re.fullmatch(r"[\w./!:#\[\]<>@+-]+", token, re.ASCII):
            raise ValueError(f"unsupported node {token!r}")
        return names.setdefault(token.lower(), len(names))

    for i, statement in enumerate(statements):
        fields = re.sub(r"\n\s*\+", " ", statement).split()
        name = fields[0].lower()
        if closed:
            raise ValueError("expected one flattened subcircuit")
        if top is None:
            if (
                name == ".option"
                and len(fields) == 2
                and fields[1].lower().startswith("scale=")
            ):
                if _number(fields[1].split("=", 1)[1]) <= 0:
                    raise ValueError("invalid .option scale")
                continue
            if name != ".subckt" or len(fields) < 3:
                raise ValueError("expected a flattened .subckt with explicit ports")
            top = fields[1].lower()
            ports = [node(x) for x in fields[2:]]
            if len(set(ports)) != len(ports):
                raise ValueError("duplicate subcircuit port")
            boundary.update(ports)
            continue
        if name == ".ends":
            if len(fields) > 2 or (len(fields) == 2 and fields[1].lower() != top):
                raise ValueError("mismatched .ends")
            closed = True
            continue
        if name in references:
            raise ValueError(f"duplicate element {name}")
        references.add(name)
        if name[0] in "rc":
            if len(fields) != 4:
                raise ValueError(f"unsupported passive parameters on {name}")
            a, b, value = node(fields[1]), node(fields[2]), _number(fields[3])
            if a == b or (name[0] == "r" and value <= 0):
                raise ValueError(
                    f"expected distinct terminals and positive resistance on {name}"
                )
            if name[0] == "c":
                boundary.update((a, b))
                capacitors.append((i, a, b, value))
            else:
                resistors.append((i, a, b, value))
            continue
        if (
            name[0] in "xm"
            and len(fields) >= 6
            and re.fullmatch(r"sky130_fd_pr__[np]fet_\w+", fields[5], re.IGNORECASE)
        ):
            terminals = fields[1:5]
            params = fields[6:]
        elif (
            name.startswith("x")
            and len(fields) >= 4
            and re.fullmatch(r"sky130_fd_pr__cap_mim_\w+", fields[3], re.IGNORECASE)
        ):
            terminals = fields[1:3]
            params = fields[4:]
        elif (
            name.startswith("vtv3mis_")
            and len(fields) == 5
            and fields[3].lower() == "dc"
        ):
            _number(fields[4])
            terminals, params = fields[1:3], []
        else:
            raise ValueError(f"unsupported element or directive {name}")
        for param in params:
            key, sep, value = param.partition("=")
            if not sep or not key.isidentifier():
                raise ValueError(f"unsupported device parameter {param!r}")
            _number(value)
        devices.update(node(x) for x in terminals)
    if not closed:
        raise ValueError("missing .ends")
    boundary.update(devices)
    boundary.update(
        i for key, i in names.items() if key in ("0", "gnd") or key.endswith("!")
    )
    if max(len(names), 2 * len(resistors)) >= 2**31:
        raise ValueError("circuit exceeds 32-bit index limits")
    return Circuit(
        statements,
        list(names),
        ports,
        devices,
        boundary,
        _Passive.from_rows(resistors),
        _Passive.from_rows(capacitors),
    )


# One work item per directed resistor. Each round doubles the path length.
# Ping-pong buffers avoid reading a neighbour's partial update.
_KERNEL = """
#ifdef VR_CUDA
#define KERNEL extern "C" __global__
#define PTR
#define INDEX (blockIdx.x * blockDim.x + threadIdx.x)
#else
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define KERNEL __kernel
#define PTR __global
#define INDEX get_global_id(0)
#endif
KERNEL void jump(PTR const int *link, PTR const int *tail,
                 PTR const double *r, PTR int *out_link,
                 PTR int *out_tail, PTR double *out_r, int n) {
    size_t i = INDEX;
    if (i >= (size_t)n) return;
    int j = link[i];
    out_link[i] = j < 0 ? -1 : link[j];
    out_tail[i] = j < 0 ? tail[i] : tail[j];
    out_r[i] = j < 0 ? r[i] : r[i] + r[j];
}

KERNEL void stars(PTR const double *r, PTR double *out, int d, int n) {
    size_t row = INDEX;
    if (row >= (size_t)n) return;
    size_t base = row * d;
    size_t k = row * (d * (d - 1) / 2);
    double g = 0.0;
    for (int i = 0; i < d; i++) g += 1.0 / r[base + i];
    for (int i = 0; i < d; i++)
        for (int j = i + 1; j < d; j++)
            out[k++] = (r[base + i] * r[base + j]) * g;
}
"""


@lru_cache(maxsize=2)
def _opencl(backend):
    if backend not in ("opencl", "opencl-cpu", "gpu"):
        raise ValueError("unknown backend")
    import pyopencl as cl

    kind = {
        "gpu": cl.device_type.GPU,
        "opencl-cpu": cl.device_type.CPU,
        "opencl": cl.device_type.ALL,
    }[backend]
    devices = [
        d
        for p in cl.get_platforms()
        for d in p.get_devices(kind)
        if "cl_khr_fp64" in d.extensions.split()
    ]
    if not devices:
        raise RuntimeError(f"no FP64 OpenCL device available for {backend}")
    ctx = cl.Context([devices[0]])
    queue = cl.CommandQueue(ctx)
    return queue, cl.Program(ctx, _KERNEL).build()


@lru_cache(maxsize=4)
def _cuda_kernels(device_id):
    """Compile the same FP64 kernels for the current CuPy device."""
    import cupy as cp

    props = cp.cuda.runtime.getDeviceProperties(device_id)
    module = cp.RawModule(
        code="#define VR_CUDA 1\n" + _KERNEL, options=("--fmad=false",)
    )
    return (
        props["name"].decode(),
        module.get_function("jump"),
        module.get_function("stars"),
    )


def _launch(kernel, n, *args):
    kernel(((n + 255) // 256,), (256,), (*args, np.int32(n)))


def _jump(link, tail, resistance, rounds, backend):
    if backend == "numpy":
        for _ in range(rounds):
            idx = np.flatnonzero(link >= 0)
            if not idx.size:
                break
            j = link[idx]
            resistance[idx] += resistance[j]
            tail[idx] = tail[j]
            link[idx] = link[j]
        return "NumPy"
    if backend == "cuda":
        import cupy as cp

        name, jump, _ = _cuda_kernels(cp.cuda.runtime.getDevice())
        if rounds:
            arrays = link, tail, resistance
            src = tuple(cp.asarray(a) for a in arrays)
            dst = tuple(cp.empty_like(a) for a in src)
            for _ in range(rounds):
                _launch(jump, len(link), *src, *dst)
                src, dst = dst, src
            for host, device in zip(arrays, src):
                device.get(out=host)
        return name
    import pyopencl as cl

    queue, program = _opencl(backend)
    if not rounds:
        return queue.device.name.strip()
    ctx = queue.context
    kernel = cl.Kernel(program, "jump")
    flags = cl.mem_flags
    arrays = (link, tail, resistance)
    src = [
        cl.Buffer(ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=a)
        for a in arrays
    ]
    dst = [cl.Buffer(ctx, flags.READ_WRITE, a.nbytes) for a in arrays]
    for _ in range(rounds):
        kernel(queue, link.shape, None, *src, *dst, np.int32(len(link)))
        src, dst = dst, src
    for a, buf in zip(arrays, src):
        cl.enqueue_copy(queue, a, buf)
    return queue.device.name.strip()


def _chains(circuit, backend, verify):
    r = circuit.resistors
    n = len(r.value)
    if not n:
        return r, "no resistor edges"
    source = r.ends.ravel()
    degree = np.bincount(source, minlength=len(circuit.names))
    interior = degree == 2
    interior[list(circuit.boundary)] = False

    # h and h XOR 1 have opposite directions. At each interior node the two
    # outgoing half-edges are paired, giving a unique non-backtracking walk.
    order = np.argsort(source, kind="stable").astype(np.int32)
    h = order[interior[source[order]]]
    mate = np.full(2 * n, -1, dtype=np.int32)
    mate[h] = h[np.arange(len(h)) ^ 1]
    initial_link = mate.reshape(n, 2)[:, ::-1].flatten()
    link = initial_link.copy()
    tail = np.arange(2 * n, dtype=np.int32)
    sums = np.repeat(r.value, 2)
    # A terminating chain visits each unprotected interior at most once.
    rounds = int(np.count_nonzero(interior)).bit_length()
    device = _jump(link, tail, sums, rounds, backend)
    if verify and backend != "numpy":
        t0, r0 = np.arange(2 * n, dtype=np.int32), np.repeat(r.value, 2)
        _jump(initial_link, t0, r0, rounds, "numpy")
        if not (
            np.array_equal(link, initial_link)
            and np.array_equal(tail, t0)
            and np.array_equal(sums, r0)
        ):
            raise RuntimeError(
                "Device and NumPy disagree on chain topology or resistance"
            )
    destination = source[tail ^ 1]
    # Take one orientation per path. Retain closed walks and unrooted cycles
    # verbatim, since dropping them could hide a singular floating component.
    start = np.flatnonzero((mate < 0) & (source < destination))
    cycles = np.flatnonzero((link[::2] >= 0) | (destination[::2] == destination[1::2]))
    return _Passive(
        np.concatenate((r.index[start // 2], r.index[cycles])),
        np.vstack(
            (np.column_stack((source[start], destination[start])), r.ends[cycles])
        ),
        np.concatenate((sums[start], r.value[cycles])),
    ), device


def _parallel(parts, resistor):
    if not parts.index.size:
        return parts
    # Magic can emit signed compensation capacitors. Keep every capacitor
    # separate in that case to avoid cancelling values during reduction.
    if not resistor and np.any(parts.value <= 0):
        return parts
    ends = np.sort(parts.ends, axis=1)
    order = np.lexsort((ends[:, 1], ends[:, 0]))
    starts = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(ends[order], axis=0), axis=1))]
    rep = order[starts]
    value = parts.value[order]
    if resistor:
        equiv = 1.0 / np.add.reduceat(1.0 / value, starts)
        single = np.diff(np.r_[starts, len(order)]) == 1
        equiv[single] = value[starts[single]]
    else:
        equiv = np.add.reduceat(value, starts)
    if not np.all(np.isfinite(equiv) & (equiv > 0)):
        raise ValueError("invalid equivalent passive value")
    return _Passive(parts.index[rep], parts.ends[rep], equiv)


def _star_values(arms, backend, verify):
    """Batched Gaussian elimination of independent star centers."""
    width = arms.shape[1]
    i, j = np.triu_indices(width, k=1)
    if backend == "numpy" or verify:
        total = np.sum(1.0 / arms, axis=1)
        ref = arms[:, i] * arms[:, j] * total[:, None]
        if backend == "numpy":
            return ref
    shape = (len(arms), len(i))
    if backend == "cuda":
        import cupy as cp

        _, _, stars = _cuda_kernels(cp.cuda.runtime.getDevice())
        src = cp.asarray(arms, order="C")
        dst = cp.empty(shape, dtype=cp.float64)
        _launch(stars, len(arms), src, dst, np.int32(width))
        result = dst.get()
    else:
        import pyopencl as cl

        queue, program = _opencl(backend)
        f = cl.mem_flags
        result = np.empty(shape, dtype=np.float64)
        src = cl.Buffer(queue.context, f.READ_ONLY | f.COPY_HOST_PTR, hostbuf=arms)
        dst = cl.Buffer(queue.context, f.WRITE_ONLY, result.nbytes)
        cl.Kernel(program, "stars")(
            queue, (len(arms),), None, src, dst, np.int32(width), np.int32(len(arms))
        )
        cl.enqueue_copy(queue, result, dst)
    if verify and not np.allclose(result, ref, rtol=1e-13, atol=0):
        raise RuntimeError("Device and NumPy disagree on star elimination")
    return result


def _stars(circuit, r, backend, verify, max_degree):
    # One greedy independent set, lower degree first. All pivots are diagonal
    # within this set, so every center can be eliminated simultaneously.
    if max_degree == 2 or not len(r.index):
        return r, 0
    source = r.ends.ravel()
    degree = np.bincount(source, minlength=len(circuit.names))
    eligible = (degree >= 3) & (degree <= max_degree)
    eligible[list(circuit.boundary)] = False
    order = np.argsort(source, kind="stable")
    offsets = np.cumsum(degree) - degree
    keep = np.ones(len(r.index), dtype=bool)
    ends, values = [], []
    count = 0
    for d in range(3, max_degree + 1):
        centers = []
        for center in np.flatnonzero(eligible & (degree == d)):
            if not eligible[center]:
                continue
            k = offsets[center]
            eligible[source[order[k : k + d] ^ 1]] = False
            centers.append(center)
        if not centers:
            continue
        count += len(centers)
        incident = order[offsets[centers, None] + np.arange(d)]
        keep[incident // 2] = False
        leaves = source[incident ^ 1]
        i, j = np.triu_indices(d, k=1)
        ends.append(np.stack((leaves[:, i], leaves[:, j]), axis=-1).reshape(-1, 2))
        values.append(_star_values(r.value[incident // 2], backend, verify).ravel())
    if not count:
        return r, 0
    # Each new branch has a synthetic index after the original statements.
    first = len(circuit.statements)
    new = np.arange(first, first + sum(map(len, values)), dtype=np.intp)
    return _parallel(
        _Passive(
            np.concatenate((r.index[keep], new)),
            np.vstack([r.ends[keep], *ends]),
            np.concatenate([r.value[keep], *values]),
        ),
        True,
    ), count


def _check_matrix(original, reduced):
    """Independently stamp both passive networks and compare at retained nodes."""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import spsolve

    def stamp(parts, weights, size):
        rows = np.repeat(np.arange(len(weights)), 2)
        a = csr_matrix(
            (np.tile([1.0, -1.0], len(weights)), (rows, parts.ends.ravel())),
            shape=(len(weights), size),
        )
        return (a.T @ diags(weights) @ a).tocsr()

    def matrices(net):
        r, c = net.resistors, net.capacitors
        return (
            stamp(r, 1.0 / r.value, len(net.names)),
            stamp(c, c.value, len(net.names)),
        )

    def delta(ref, actual):
        error = float(np.max(np.abs(ref - actual)))
        scale = float(np.max(np.abs(ref)))
        if (
            not math.isfinite(error)
            or not math.isfinite(scale)
            or error > 1e-10 * scale
        ):
            raise RuntimeError("passive matrix mismatch")
        return error

    names = {name: i for i, name in enumerate(original.names)}
    keep = np.array([names[name] for name in reduced.names], dtype=np.intp)
    remove = np.setdiff1d(np.arange(len(original.names)), keep)
    if original.boundary.intersection(remove):
        raise RuntimeError("a protected node disappeared")
    g, c = matrices(original)
    u, v = matrices(reduced)
    schur = g[keep][:, keep]
    if len(remove):
        pivot = g[remove][:, remove]
        cross = g[remove][:, keep]
        if pivot.nnz == len(remove):
            schur -= cross.T @ diags(1.0 / pivot.diagonal()) @ cross
        else:
            # Only solve for columns incident to eliminated nodes.
            cols = np.unique(cross.indices)
            projection = spsolve(pivot.tocsc(), cross[:, cols].tocsc())
            if isinstance(projection, np.ndarray):
                projection = csr_matrix(projection.reshape(len(remove), len(cols)))
            dilation = csr_matrix(
                (np.ones(len(cols)), (np.arange(len(cols)), cols)),
                shape=(len(cols), len(keep)),
            )
            schur -= cross.T @ projection @ dilation
        # A Laplacian has zero row sum. Recover its diagonal from the
        # off-diagonals to avoid subtracting nearly identical conductances
        # for long chains with a very low resistance first branch.
        schur.setdiag(0)
        schur.setdiag(-np.asarray(schur.sum(axis=1)).ravel())
    return {
        "max_abs_conductance_error_s": delta(schur, u),
        "max_abs_capacitance_error_f": delta(c[keep][:, keep], v),
    }


def _port_groups(circuit):
    roots = list(range(len(circuit.names)))

    def root(a):
        while a != roots[a]:
            roots[a] = roots[roots[a]]
            a = roots[a]
        return a

    for a, b in circuit.resistors.ends.tolist():
        roots[root(a)] = root(b)
    groups = {}
    for port in circuit.ports:
        groups.setdefault(root(port), []).append(circuit.names[port])
    return [group for group in groups.values() if len(group) > 1]


def reduce_pex(text: str, backend="numpy", verify=False, show_nets=False, max_degree=2):
    if backend == "cpu":
        backend = "numpy"
    if backend not in ("gpu", "opencl", "opencl-cpu", "numpy", "cuda"):
        raise ValueError("invalid backend")
    if not 2 <= max_degree <= 10:
        raise ValueError("max_degree must be in [2, 10]")
    circuit = parse(text)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        paths, device = _chains(circuit, backend, verify)
        resistors = _parallel(paths, True)
        resistors, stars = _stars(circuit, resistors, backend, verify, max_degree)
        capacitors = _parallel(circuit.capacitors, False)
    rows = circuit.statements.copy()
    for parts in (circuit.resistors, circuit.capacitors):
        for index in parts.index:
            rows[index] = ""
    added = []
    if stars and re.search(r"(?im)^\s*rvoltroll_", text):
        raise ValueError("Rvoltroll_ is reserved for synthesized resistors")
    for parts in (resistors, capacitors):
        for index, (a, b), value in zip(parts.index, parts.ends, parts.value):
            branch = f"{circuit.names[a]} {circuit.names[b]} {value:.17g}"
            if index >= len(rows):
                added.append(f"Rvoltroll_{index} {branch}")
            else:
                ref = circuit.statements[index].split()[0]
                rows[index] = f"{ref} {branch}"
    rows[-1:-1] = added

    groups = _port_groups(circuit)
    used = circuit.devices.union(
        circuit.resistors.ends.ravel(), circuit.capacitors.ends.ravel()
    )
    unused = [circuit.names[i] for i in circuit.ports if i not in used]
    report = {
        "diagnostic_only": True,
        "backend": backend,
        "device": device,
        "ports": len(circuit.ports),
        "nodes": len(circuit.names),
        "resistors_in": len(circuit.resistors.value),
        "series_nodes_eliminated": len(circuit.resistors.value) - len(paths.value),
        "star_nodes_eliminated": stars,
        "max_degree": max_degree,
        "resistors_out": len(resistors.value),
        "capacitors_in": len(circuit.capacitors.value),
        "capacitors_out": len(capacitors.value),
        "nonpositive_capacitors": int(np.count_nonzero(circuit.capacitors.value <= 0)),
        "unused_port_count": len(unused),
        "resistor_connected_port_group_count": len(groups),
    }
    if show_nets:
        report.update(unused_ports=unused, resistor_connected_ports=groups)
    reduced = (
        "* VoltRoll diagnostic RC reduction only\n"
        + "\n".join(filter(None, rows))
        + "\n"
    )
    if verify:
        report.update(_check_matrix(circuit, parse(reduced)))
    return reduced, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument(
        "--backend",
        choices=("cpu", "numpy", "opencl", "opencl-cpu", "gpu", "cuda"),
        default="numpy",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="check the Schur complement with SciPy and compare device kernels to NumPy",
    )
    ap.add_argument(
        "--show-nets", action="store_true", help="include private port names"
    )
    ap.add_argument(
        "--write-reduced", type=Path, help="create a NEW private diagnostic file"
    )
    ap.add_argument(
        "--max-degree",
        type=int,
        default=2,
        help="2 for chains, 3–10 adds a star-mesh pass (may add resistors)",
    )
    args = ap.parse_args(argv)
    errors = (ValueError, OSError, FloatingPointError, ImportError, RuntimeError)
    try:
        if args.backend not in ("numpy", "cpu", "cuda"):
            import pyopencl as cl

            errors = (*errors, cl.Error)
        reduced, report = reduce_pex(
            args.input.read_text(encoding="ascii"),
            args.backend,
            args.verify,
            args.show_nets,
            args.max_degree,
        )
        if args.write_reduced:
            import os

            with open(
                args.write_reduced,
                "x",
                encoding="ascii",
                opener=lambda p, f: os.open(p, f, 0o600),
            ) as out:
                out.write(reduced)
    except errors as exc:
        ap.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
