"""Same-worker CPU/OpenCL and CUDA comparisons for the isolated-cell kernel."""

import json
import os
import statistics
import time

import numpy as np

from voltroll.reference import reference
from voltroll.sram import Simulator


def main():
    cpu = Simulator("opencl-cpu")
    gpu = Simulator("cuda")
    batches = (16, 128, 1024, 4096)
    cases = []
    # Warm the worker before measuring calls. Keep CPU and GPU inputs identical.
    for sim in (cpu, gpu):
        sim.run(np.zeros((2, 6)))
    for n in batches:
        dv = np.random.default_rng(130 + n).normal(0, 0.02, (n, 6))
        timings = {"cuda": [], "cpu": []}
        outputs = {}
        for repeat in range(5):
            for tag, sim in [
                (("cuda", gpu), ("cpu", cpu)),
                (("cpu", cpu), ("cuda", gpu)),
            ][repeat % 2]:
                start = time.perf_counter()
                out, counters = sim.run(dv)
                timings[tag].append(time.perf_counter() - start)
                if tag in outputs:
                    np.testing.assert_array_equal(outputs[tag], out)
                outputs[tag] = out
        # Require numeric agreement between the two implementations, and
        # compare an evenly spaced subset with an independent Level 1 simulator.
        a, b = outputs["cuda"], outputs["cpu"]
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
        idx = np.linspace(0, n - 1, 8, dtype=int)
        ref = np.stack([reference(v) for v in dv[idx]])
        np.testing.assert_allclose(a[idx], ref, atol=1e-4, rtol=0)
        np.testing.assert_array_equal(a[idx, :, :2] >= 0.9, ref[:, :, :2] >= 0.9)
        cpu_s = statistics.median(timings["cpu"])
        gpu_s = statistics.median(timings["cuda"])
        cases.append(
            {
                "cells": n,
                "cpu_s": cpu_s,
                "gpu_s": gpu_s,
                "ratio": cpu_s / gpu_s,
                "cpu_gpu_max_v": float(np.max(np.abs(a - b))),
                "ngspice_lanes": len(idx),
                "ngspice_max_v": float(np.max(np.abs(a[idx] - ref))),
                "samples": a.size,
                "cpu_newton_evaluations": counters["newton_evaluations"],
            }
        )
    print(
        json.dumps(
            {
                "gpu": gpu.name,
                "cpu": cpu.name,
                "repeats": 5,
                "cpu_thread_cap": int(os.environ["POCL_MAX_PTHREAD_COUNT"]),
                "cases": cases,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
