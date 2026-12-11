"""Advisory MOS connectivity prefilter. Matching colours never mean LVS passed."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

_MASK = 2**31 - 1
_WORD = np.uint64
_NAME = re.compile(r"^[a-z0-9_!.:/<>+\[\]#$%-]+$")
_ATTR = re.compile(r"^[a-z_]\w*=[^\s=]+$")


@dataclass(frozen=True)
class Graph:
    # Column per transistor. Row order follows SPICE's D, G, S, B.
    nodes: np.ndarray
    devices: np.ndarray
    nets: np.ndarray
    pins: tuple[str, ...]


def _label(value):
    return int.from_bytes(
        hashlib.blake2b(value.encode(), digest_size=8).digest(), "little"
    )


def parse_spice(text: str, *, pins=(), classes=None) -> Graph:
    """Parse one flattened four-terminal MOS network. Ignore device properties.

    X wrappers are opt-in via an explicit literal model-to-class mapping.
    External identities are names, independent of pin order. Supply external
    pins for bare bodies. The literal SPICE ground node 0 is always anchored.
    """
    if isinstance(pins, str):
        raise TypeError("pins must be a sequence of names")
    classes = (
        {} if classes is None else {k.lower(): v.lower() for k, v in classes.items()}
    )
    if any(not _NAME.fullmatch(s) for pair in classes.items() for s in pair):
        raise ValueError("Expected literal model and class names")
    ports = tuple(p.lower() for p in pins)
    nets = {}
    models = {}
    names = set()
    edges, devices = [], []
    subckt = None
    ended = False
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip().lower()
        if not line or line.startswith("*"):
            continue
        fields = line.split()
        first = fields[0]
        if ended:
            raise ValueError(f"Unexpected text after end at line {i}")
        if (
            first == ".subckt"
            and subckt is None
            and not edges
            and not ports
            and len(fields) >= 2
        ):
            subckt = fields[1]
            ports = tuple(fields[2:])
            continue
        if first == ".ends" and subckt and fields[1:] in ([], [subckt]):
            ended = True
            continue
        if fields == [".end"] and not subckt:
            ended = True
            continue
        if (
            first[0] not in "mx"
            or len(fields) < 6
            or any(not _NAME.fullmatch(f) for f in fields[:6])
            or any(not _ATTR.fullmatch(f) for f in fields[6:])
        ):
            raise ValueError(f"Expected flat MOS card at line {i}")
        if first in names:
            raise ValueError(f"Duplicate instance at line {i}")
        names.add(first)
        literal = fields[5]
        if first[0] == "x" and literal not in classes:
            raise ValueError(f"Undeclared MOS wrapper at line {i}")
        model = classes.get(literal, literal)
        if model not in models:
            models[model] = _label("device:" + model)
        devices.append(models[model])
        edges.append(tuple(nets.setdefault(f, len(nets)) for f in fields[1:5]))
    if not devices or (subckt and not ended):
        raise ValueError("Missing MOS devices or .ends")
    if len(set(ports)) != len(ports) or any(not _NAME.fullmatch(p) for p in ports):
        raise ValueError("Invalid or duplicate pin")
    ports = tuple(sorted(set(ports) | ({"0"} if "0" in nets else set())))
    for pin in ports:
        nets.setdefault(pin, len(nets))
    if max(len(nets), len(devices)) > _MASK:
        raise ValueError("Graph too large")
    colours = np.full(len(nets), _label("internal"), dtype=_WORD)
    for pin in ports:
        colours[nets[pin]] = _label("pin:" + pin)
    return Graph(
        np.ascontiguousarray(np.asarray(edges, dtype=np.int32).T),
        np.asarray(devices, dtype=_WORD),
        colours,
        ports,
    )


def _mix(x):
    """SplitMix64 finalizer. All arithmetic is unsigned modulo 2**64."""
    x = (x ^ (x >> 30)) * _WORD(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * _WORD(0x94D049BB133111EB)
    return x ^ (x >> 31)


def _cpu(graph, rounds):
    d, n = graph.devices, graph.nets
    drain, gate, source, bulk = graph.nodes
    for _ in range(rounds):
        ds = _mix(n[drain] ^ _WORD(1)) + _mix(n[source] ^ _WORD(1))
        d = _mix(d + ds + _mix(n[gate] ^ _WORD(2)) + _mix(n[bulk] ^ _WORD(3)))
        accum = np.zeros_like(n)
        same = _mix(d ^ _WORD(1))
        np.add.at(accum, drain, same)
        np.add.at(accum, source, same)
        np.add.at(accum, gate, _mix(d ^ _WORD(2)))
        np.add.at(accum, bulk, _mix(d ^ _WORD(3)))
        n = _mix(n + _mix(accum))
    return d, n


_KERNELS = r"""
typedef unsigned long long U;
__device__ __forceinline__ U mix64(U x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
extern "C" __global__ void refine_mos(
    const int *term, U *dev, const U *net, U *accum, int count) {
    U i = (U)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (U)count) return;
    int a = term[i], g = term[i + count];
    int b = term[i + 2ULL*count], w = term[i + 3ULL*count];
    U ds = mix64(net[a] ^ 1) + mix64(net[b] ^ 1);
    U d = mix64(dev[i] + ds + mix64(net[g] ^ 2) + mix64(net[w] ^ 3));
    dev[i] = d;
    U shared_ds = mix64(d ^ 1);
    atomicAdd(accum + a, shared_ds);
    atomicAdd(accum + b, shared_ds);
    atomicAdd(accum + g, mix64(d ^ 2));
    atomicAdd(accum + w, mix64(d ^ 3));
}
extern "C" __global__ void refine_nets(U *net, U *accum, int count) {
    U i = (U)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (U)count) return;
    net[i] = mix64(net[i] + mix64(accum[i]));
    accum[i] = 0;
}
"""


@lru_cache
def _module():
    import cupy as cp

    return cp.RawModule(code=_KERNELS)


def _cuda(graph, rounds):
    import cupy as cp

    module = _module()
    mos = module.get_function("refine_mos")
    nets = module.get_function("refine_nets")
    term = cp.asarray(graph.nodes)
    d, n = cp.asarray(graph.devices), cp.asarray(graph.nets)
    accum = cp.zeros_like(n)
    for _ in range(rounds):
        mos(((d.size + 255) // 256,), (256,), (term, d, n, accum, np.int32(d.size)))
        nets(((n.size + 255) // 256,), (256,), (n, accum, np.int32(n.size)))
    return cp.asnumpy(d), cp.asnumpy(n)


def signature(graph: Graph, *, rounds=6, backend="cpu"):
    """Return two sorted uint64 colour arrays. CUDA includes transfer and host sorting."""
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Expected a positive number of rounds")
    if backend not in ("cpu", "cuda"):
        raise ValueError("Expected cpu or cuda backend")
    d, n, t = graph.devices, graph.nets, graph.nodes
    if (
        d.dtype != _WORD
        or n.dtype != _WORD
        or t.dtype != np.int32
        or d.ndim != 1
        or n.ndim != 1
        or t.shape != (4, d.size)
        or min(d.size, n.size) == 0
        or max(d.size, n.size) > _MASK
        or any(not a.flags.c_contiguous for a in (d, n, t))
        or t.min() < 0
        or t.max() >= n.size
    ):
        raise ValueError("Invalid graph layout or terminal index")
    dev, net = (_cpu if backend == "cpu" else _cuda)(graph, rounds)
    return np.sort(dev), np.sort(net)


def screen(a: Graph, b: Graph, *, rounds=6, backend="cpu"):
    """A mismatch concerns the stated graph model only. Always run full LVS."""
    if (
        a.pins != b.pins
        or a.devices.size != b.devices.size
        or a.nets.size != b.nets.size
    ):
        return "different"
    x = signature(a, rounds=rounds, backend=backend)
    y = signature(b, rounds=rounds, backend=backend)
    return (
        "unresolved"
        if all(np.array_equal(i, j) for i, j in zip(x, y, strict=True))
        else "different"
    )
