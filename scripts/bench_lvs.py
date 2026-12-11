"""Time three synthetic, already parsed MOS graphs. No PDK or layout required."""

import argparse
import json
import statistics
import time

import numpy as np

from voltroll.lvs import parse_spice, signature


def array(rows, cols, *, rename=False, fault=False):
    pins = ["vdd", "vss"] + [f"wl{i}" for i in range(rows)]
    pins += [f"{bit}{j}" for bit in ("bl", "br") for j in range(cols)]
    lines = []
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        q, qb = (f"t{i}a", f"t{i}b") if rename else (f"q{i}", f"qb{i}")
        for drain, gate, source, bulk, mos in (
            (q, q if fault and i == 0 else qb, "vss", "vss", "n"),
            (q, qb, "vdd", "vdd", "p"),
            (qb, q, "vss", "vss", "n"),
            (qb, q, "vdd", "vdd", "p"),
            (q, f"wl{r}", f"bl{c}", "vss", "n"),
            (qb, f"wl{r}", f"br{c}", "vss", "n"),
        ):
            if rename:
                drain, source = source, drain
            lines.append(f"m{len(lines)} {drain} {gate} {source} {bulk} {mos}")
    if rename:
        lines.reverse()
    return parse_spice("\n".join(lines), pins=pins)


def equal(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    rows, cols = 128, 256
    rounds = 6
    repeats = 5
    start = time.perf_counter()
    graphs = (
        array(rows, cols),
        array(rows, cols, rename=True),
        array(rows, cols, rename=True, fault=True),
    )
    prep = time.perf_counter() - start

    def run(backend):
        begin = time.perf_counter()
        sigs = [signature(graph, backend=backend, rounds=rounds) for graph in graphs]
        return sigs, time.perf_counter() - begin

    ref, _ = run("cpu")
    if not equal(ref[0], ref[1]) or equal(ref[0], ref[2]):
        raise RuntimeError("Connectivity control failed")
    result = {
        "method": "MOS connectivity only, 6T SRAM, unsigned 64-bit WL, sorted device and net colours",
        "devices_per_graph": graphs[0].devices.size,
        "nets_per_graph": graphs[0].nets.size,
        "graphs_per_batch": len(graphs),
        "prep_s": prep,
        "rounds": rounds,
        "repeats": repeats,
        "rename_swap_reverse": "unresolved",
        "gate_rewired": "different",
        "scope": "seconds per three parsed graphs, including host sort and any transfers",
    }
    cpu = []
    gpu = []
    if not args.cpu_only:
        first, first_s = run("cuda")
        import cupy as cp

        result["gpu"] = cp.cuda.runtime.getDeviceProperties(
            cp.cuda.runtime.getDevice()
        )["name"].decode()
        result["cupy"] = cp.__version__
        result["first_cuda_s"] = first_s
        if not all(equal(a, b) for a, b in zip(first, ref, strict=True)):
            raise RuntimeError("CUDA first-run mismatch")
    for _ in range(repeats):
        cpu.append(run("cpu")[1])
        if not args.cpu_only:
            sigs, elapsed = run("cuda")
            if not all(equal(a, b) for a, b in zip(sigs, ref, strict=True)):
                raise RuntimeError("CUDA warm mismatch")
            gpu.append(elapsed)
    result["cpu_median_s"] = statistics.median(cpu)
    if gpu:
        result["cuda_warm_median_s"] = statistics.median(gpu)
        result["warm_speedup"] = statistics.median(cpu) / statistics.median(gpu)
        result["identical_arrays"] = True
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
