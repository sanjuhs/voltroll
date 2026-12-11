"""Sequential, generated CUDA scaling controls. Emit one JSON line per result."""

import argparse
import gc
import json
import os
import shutil
from statistics import median
from time import perf_counter

# Set limits before importing NumPy, PoCL or any engine. Run no parallel suites.
for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["POCL_MAX_PTHREAD_COUNT"] = str(
    max(
        1,
        min(
            int(os.environ.get("POCL_MAX_PTHREAD_COUNT", "4")),
            4,
            len(os.sched_getaffinity(0)),
        ),
    )
)


def emit(kind, **data):
    print(
        json.dumps({"case": kind, **data}, separators=(",", ":"), allow_nan=False),
        flush=True,
    )


def ms(value):
    return round(value * 1000, 5)


def timed(fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    return result, perf_counter() - start


def check_budget(args):
    if perf_counter() >= args.stop:
        raise TimeoutError("Sweep incomplete. Time budget reached between evaluations.")


def sram(args):
    import numpy as np

    from voltroll.reference import reference
    from voltroll.sram import Simulator

    cpu = Simulator("opencl-cpu")
    gpu = Simulator("cuda")
    zero = np.zeros((1, 6))
    # Include JIT and first allocation in a separate cold-start receipt.
    (a, _), cpu_init = timed(cpu.run, zero)
    (b, _), gpu_init = timed(gpu.run, zero)
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10, equal_nan=False)
    del a, b
    emit(
        "sram_start",
        cpu=cpu.name,
        gpu=gpu.name,
        cpu_first_ms=ms(cpu_init),
        cuda_first_ms=ms(gpu_init),
        steps_per_lane=6000,
        samples_per_lane=48,
        ngspice=bool(args.ngspice),
    )
    for power in range(args.max_power + 1):
        check_budget(args)
        n = 1 << power
        shifts = np.random.default_rng(130 + n).normal(0, 0.02, (n, 6))
        # The large-batch reference includes first and last lanes and spans
        # the entire batch. Only matched sizes are eligible for speed ratios.
        indices = np.linspace(
            0, n - 1, n if n <= args.full_cpu else args.sample, dtype=int
        )
        cpu_inputs = shifts[indices]
        # Warm size-dependent host compilation and allocation just as for CUDA.
        truth, _ = cpu.run(cpu_inputs)
        cpu_times = []
        for _ in range(args.repeats if n == len(indices) else 1):
            check_budget(args)
            (host_repeat, _), elapsed = timed(cpu.run, cpu_inputs)
            if not np.array_equal(truth, host_repeat):
                raise RuntimeError(f"Nonrepeatable CPU trajectory at n={n}")
            cpu_times.append(elapsed)
        check_budget(args)
        (baseline, _), first = timed(gpu.run, shifts)
        sampled = baseline[indices]
        np.testing.assert_allclose(
            sampled, truth, rtol=1e-10, atol=1e-10, equal_nan=False
        )
        np.testing.assert_array_equal(sampled[:, :, :2] >= 0.9, truth[:, :, :2] >= 0.9)
        max_error = float(np.max(np.abs(sampled - truth)))
        # One independent ngspice reference per batch, drawn from the CPU subset.
        ref_error = None
        if args.ngspice:
            idx = indices[len(indices) // 2]
            ref = reference(shifts[idx], args.ngspice)
            np.testing.assert_allclose(
                baseline[idx], ref, rtol=0, atol=1e-4, equal_nan=False
            )
            np.testing.assert_array_equal(
                baseline[idx, :, :2] >= 0.9, ref[:, :2] >= 0.9
            )
            ref_error = float(np.max(np.abs(baseline[idx] - ref)))
        wall, kernel = [], []
        for _ in range(args.repeats):
            check_budget(args)
            (out, stats), elapsed = timed(gpu.run, shifts)
            if not np.array_equal(out, baseline):
                raise RuntimeError(f"Nonrepeatable CUDA trajectory at n={n}")
            wall.append(elapsed)
            kernel.append(stats["kernel_s"])
            del out
        g = median(wall)
        c = median(cpu_times)
        emit(
            "sram",
            lanes=n,
            cpu_lanes=len(indices),
            ngspice_lanes=int(bool(args.ngspice)),
            ngspice_max_v=ref_error,
            cpu_max_v=max_error,
            cpu_ms=ms(c),
            cuda_first_ms=ms(first),
            cuda_ms=ms(g),
            kernel_ms=ms(median(kernel)),
            cuda_lanes_per_s=round(n / g, 1),
            speedup=round(c / g, 4) if len(indices) == n else None,
            newton=stats["newton_evaluations"],
            all_cuda_repeats_equal=True,
        )
        del baseline, truth, shifts, sampled, cpu_inputs


def geometry(args):
    from bench_geometry import benchmark

    from voltroll.geometry import CUDAQuery

    query = CUDAQuery()
    for rows, cols in ((8, 16), (64, 128), (256, 512)):
        check_budget(args)
        emit("geometry", all_rows_equal=True, **benchmark(query, rows, cols, 19, 415))


def hpwl(args):
    from bench_hpwl import run

    for size in (256, 4096, 65536):
        check_budget(args)
        _, record = run(16, size // 2, size, 2026, "mixed")
        emit("hpwl", all_nets_equal=True, **record)


def exact(rows, expected):
    import numpy as np

    for a, b in zip(rows, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def paired(args, control, trial, validate):
    # Each callable returns host data. The first call is checked but untimed.
    ref = control()
    validate(trial(), ref)
    cpu, gpu = [], []
    for i in range(args.repeats):
        check_budget(args)
        if i % 2:
            out, b = timed(trial)
            ref, a = timed(control)
        else:
            ref, a = timed(control)
            out, b = timed(trial)
        validate(out, ref)
        cpu.append(a)
        gpu.append(b)
    return {"cpu_ms": ms(median(cpu)), "cuda_ms": ms(median(gpu))}


def antenna(args):
    import numpy as np

    from voltroll import antenna as ant

    for n in (1024, 16384, 262144):
        rng = np.random.default_rng(n + 9)
        gate = rng.integers(0, 4096, n)
        gate[::8] = 0
        factors = np.array([[50, 1], [3, 1], [75, 1], [3, 1], [400, 1], [6, 1]])
        area = rng.integers(0, 4096, (6, n)) * factors[:, :1]
        merges = rng.integers(0, n, (n // 16, 3))
        merges[:, 0] %= 6
        plan, prep = timed(ant.prepare, gate, area, factors, merges)
        times = paired(
            args,
            lambda p=plan: ant.cpu(p),
            lambda p=plan: ant.CUDAQuery(p).run(),
            exact,
        )
        emit(
            "antenna",
            nets=n,
            stages=6,
            prep_ms=ms(prep),
            all_areas_and_status_equal=True,
            **times,
        )


def pex(args):
    import numpy as np
    from bench_pex import compare, synthetic, validate

    from voltroll.pex import _star_values, reduce_pex

    for n in (8, 128, 1024):
        check_budget(args)
        deck = synthetic(317, n)

        def reduce(mode, text=deck):
            return reduce_pex(text, mode, max_degree=10)[0]

        times = paired(
            args, lambda fn=reduce: fn("numpy"), lambda fn=reduce: fn("cuda"), validate
        )
        emit("pex", stars=n, all_endpoints_and_values_checked=True, **times)
    for n in (1024, 16384, 262144):
        arms = np.random.default_rng(33 + n).uniform(1, 500, (n, 6))
        times = paired(
            args,
            lambda a=arms: _star_values(a, "numpy", False),
            lambda a=arms: _star_values(a, "cuda", False),
            compare,
        )
        emit("pex_stars", stars=n, degree=6, all_values_checked=True, **times)


def lvs(args):
    from bench_lvs import array, equal

    from voltroll.lvs import signature

    for rows, cols in ((16, 16), (64, 64), (128, 256)):
        check_budget(args)
        graph, prep = timed(array, rows, cols)
        ref = signature(graph)
        # The rewired gate must be distinguishable independently of renaming.
        if equal(ref, signature(array(rows, cols, rename=True, fault=True))):
            raise RuntimeError("Rewired graph undetected")
        times = paired(
            args,
            lambda g=graph: signature(g, backend="cpu"),
            lambda g=graph: signature(g, backend="cuda"),
            exact,
        )
        emit(
            "lvs",
            cells=rows * cols,
            devices=int(graph.devices.size),
            prep_ms=ms(prep),
            all_colours_equal=True,
            cpu_fault_detected=True,
            **times,
        )


def main():
    cases = {fn.__name__: fn for fn in (sram, geometry, antenna, hpwl, pex, lvs)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=list(cases), default=list(cases))
    parser.add_argument("--max-power", type=int, default=20, choices=range(22))
    parser.add_argument("--full-cpu", type=int, default=4096)
    parser.add_argument("--sample", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--seconds", type=int, default=315, help="Soft time limit between evaluations"
    )
    parser.add_argument(
        "--ngspice",
        default=shutil.which("ngspice"),
        help="Optional ngspice 47 KLU binary. Pass an empty string to skip",
    )
    args = parser.parse_args()
    if not 2 <= args.sample <= args.full_cpu or min(args.seconds, args.repeats) < 1:
        parser.error("Need 2 <= sample <= full-cpu and positive repeats and seconds")
    start = perf_counter()
    args.stop = start + args.seconds
    import cupy as cp

    device = cp.cuda.runtime.getDeviceProperties(0)["name"]
    emit(
        "start",
        gpu=device.decode() if isinstance(device, bytes) else str(device),
        cupy=cp.__version__,
        cpu_cap=int(os.environ["POCL_MAX_PTHREAD_COUNT"]),
        repeats=args.repeats,
        max_power=args.max_power,
        full_cpu=args.full_cpu,
        sample=args.sample,
        units="ms",
        cases=args.cases,
    )
    for name in args.cases:
        check_budget(args)
        cases[name](args)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    emit("finish", elapsed_s=round(perf_counter() - start, 3), completed=args.cases)


if __name__ == "__main__":
    main()
