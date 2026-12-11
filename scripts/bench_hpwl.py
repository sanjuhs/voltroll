"""Check integer HPWL on synthetic placements. A CUDA device is mandatory."""

import json
from statistics import median
from time import perf_counter

import numpy as np

from voltroll.hpwl import CUDAHPWL, Netlist, cpu_hpwl


def example(batches, cells, nets, seed, mode="mixed"):
    rng = np.random.default_rng(seed)
    degrees = rng.integers(1, 9, size=nets)
    if mode == "wide":
        degrees = rng.integers(17, 301, size=nets)
    elif mode == "mixed":
        degrees[::13] = rng.integers(17, 130, size=len(degrees[::13]))
        degrees[:10] = (1, 2, 15, 16, 17, 31, 32, 33, 129, 1025)
    edges = np.r_[0, degrees.cumsum()]
    pins = rng.integers(0, cells, size=edges[-1], dtype=np.int32)
    shift = rng.integers(-2500, 2500, size=(len(pins), 2), dtype=np.int32)
    xy = rng.integers(-2_000_000, 2_000_000, size=(batches, cells, 2), dtype=np.int32)
    # Exercise both signs of int32 coordinate overflow before extrema.
    lo, hi = -(2**31), 2**31 - 1
    xy[0, 0] = (lo, hi)
    xy[0, 1] = (hi, lo)
    pins[-2:] = (0, 1)
    shift[-2:] = [(lo, hi), (hi, lo)]
    return Netlist(edges, pins, shift), xy


def run(batches, cells, nets, seed, mode):
    netlist, xy = example(batches, cells, nets, seed, mode)
    start = perf_counter()
    expected = cpu_hpwl(netlist, xy)
    cpu = perf_counter() - start
    start = perf_counter()
    score = CUDAHPWL(netlist)
    setup = perf_counter() - start
    times = []
    for _ in range(6):
        start = perf_counter()
        result = score(xy)
        times.append(perf_counter() - start)
        np.testing.assert_array_equal(result, expected)

    def ms(t):
        return round(t * 1e3, 4)

    return score.name, {
        "mode": mode,
        "placements": batches,
        "cells": cells,
        "nets": nets,
        "pins": len(netlist.pins),
        "first_hpwl_dbu": int(expected[0].sum()),
        "cpu_reference_ms": ms(cpu),
        "device_setup_ms": ms(setup),
        "cuda_first_ms": ms(times[0]),
        "cuda_median_ms": ms(median(times[1:])),
    }


def main():
    device = None
    runs = []
    for args in [
        (7, 521, 1031, 82, "short"),
        (5, 3079, 509, 187, "wide"),
        (23, 16281, 32771, 842, "mixed"),
    ]:
        device, report = run(*args)
        runs.append(report)
    print(
        json.dumps(
            {"device": device, "all_nets_equal": True, "runs": runs},
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
