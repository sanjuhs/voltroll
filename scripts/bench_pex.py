#!/usr/bin/env python3
"""Compare VoltRoll CUDA or OpenCL RC reductions with the NumPy reference."""

import argparse
import json
import random
import statistics
import time
from itertools import pairwise

import numpy as np

from voltroll.pex import _star_values, parse, reduce_pex


def synthetic(seed, count):
    """Shuffled signed-capacitance networks with mixed chain and star degrees."""
    rng = random.Random(seed)
    ports = [f"p{k}" for k in range(24)]
    lines = []
    for k in range(count):
        leaves = rng.sample(ports, 3 + (k + seed) % 8)
        for j, leaf in enumerate(leaves):
            path = (
                [f"s{k}"] + [f"n{k}_{j}_{m}" for m in range(rng.randrange(6))] + [leaf]
            )
            for a, b in pairwise(path):
                if rng.randrange(2):
                    a, b = b, a
                lines.append(f"R{len(lines)} {a} {b} {rng.uniform(1, 500):.12g}")
        value = rng.uniform(0.05, 8)
        if k == 0 and seed % 2:
            value *= -1
        lines.append(f"C{k} {leaves[0]} {leaves[-1]} {value:.12g}f")
    rng.shuffle(lines)
    return "\n".join([".subckt bench " + " ".join(ports), *lines, ".ends"])


def timed(fn, *args):
    t = time.perf_counter()
    value = fn(*args)
    return value, (time.perf_counter() - t) * 1e3


def compare(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-13, atol=0, equal_nan=False)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite passive values")
    return float(np.max(np.abs(a - b) / np.abs(b)))


def validate(ref, candidate):
    left, right = parse(ref), parse(candidate)
    if left.names != right.names or left.ports != right.ports:
        raise ValueError("changed node identity")
    worst = 0.0
    for a, b in (
        (left.resistors, right.resistors),
        (left.capacitors, right.capacitors),
    ):
        np.testing.assert_array_equal(a.ends, b.ends)
        worst = max(worst, compare(b.value, a.value))
    return worst


def benchmark(backend):
    decks = [synthetic(i, n) for i, n in enumerate((8, 9, 10, 15, 24, 35, 80, 256))]
    # Includes device setup, JIT/cache lookup, transfers, host work and output.
    (_, initial), first_ms = timed(reduce_pex, decks[0], backend, False, False, 10)
    totals = dict.fromkeys(
        (
            "resistors_in",
            "resistors_out",
            "capacitors_in",
            "capacitors_out",
            "star_nodes_eliminated",
            "series_nodes_eliminated",
        ),
        0,
    )
    worst, g_err, c_err = 0.0, 0.0, 0.0
    for deck in decks:
        ref, _ = reduce_pex(deck, "numpy", max_degree=10)
        reduced, info = reduce_pex(deck, backend, verify=True, max_degree=10)
        worst = max(worst, validate(ref, reduced))
        g_err = max(g_err, info["max_abs_conductance_error_s"])
        c_err = max(c_err, info["max_abs_capacitance_error_f"])
        for key in totals:
            totals[key] += info[key]
    if min(totals.values()) <= 0:
        raise ValueError("empty workload")

    def whole_batch(mode):
        for text in decks:
            reduce_pex(text, mode, max_degree=10)

    # The isolated star transform includes input and output copies. It excludes
    # parsing, partitioning, network assembly and the independent Schur check.
    arms = np.random.default_rng(37).uniform(1, 500, size=(65536, 6))
    ref = _star_values(arms, "numpy", False)
    star_err = compare(_star_values(arms, backend, False), ref)
    latency = {}
    for op in ("full_batch", "stars_only"):
        samples = {"numpy": [], backend: []}
        for k in range(3):
            for mode in list(samples) if k % 2 == 0 else reversed(samples):
                if op == "full_batch":
                    _, ms = timed(whole_batch, mode)
                else:
                    result, ms = timed(_star_values, arms, mode, False)
                    compare(result, ref)
                samples[mode].append(ms)
        latency[op] = {k: round(statistics.median(v), 4) for k, v in samples.items()}
    return {
        "verified": True,
        "backend": backend,
        "device": initial["device"],
        "decks": len(decks),
        "totals": totals,
        "max_relative_value_error": worst,
        "max_abs_G_error_S": g_err,
        "max_abs_C_error_F": c_err,
        "isolated_stars": len(arms),
        "isolated_degree": arms.shape[1],
        "isolated_max_relative_error": star_err,
        "first_candidate_ms": round(first_ms, 4),
        "warm_median_ms": latency,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=["cuda", "gpu", "opencl-cpu"], default="cuda"
    )
    opts = parser.parse_args()
    print(json.dumps(benchmark(opts.backend), allow_nan=False))
