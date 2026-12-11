"""Batched, stateful 6T SRAM Level 1 experiment. No foundry-grade verdict."""

import argparse
import json
import time
from pathlib import Path

import numpy as np


class Simulator:
    """Keep the program, command queue, and buffers alive across rollouts."""

    def __init__(self, backend="gpu", index=0):
        self.cuda = backend == "cuda"
        if self.cuda:
            import cupy as cp

            if index < 0 or index >= cp.cuda.runtime.getDeviceCount():
                raise RuntimeError("no CUDA device at requested index")
            with cp.cuda.Device(index) as device:
                self.device = device
                self.name = cp.cuda.runtime.getDeviceProperties(index)["name"].decode()
                prelude = Path(__file__).with_name("cuda_prelude.cuh").read_text()
                src = prelude + Path(__file__).with_name("sram.cl").read_text()
                self.kernel = cp.RawKernel(src, "transient", options=("--fmad=false",))
                self.capacity = 0
            return
        import pyopencl as cl

        kind = {"gpu": cl.device_type.GPU, "opencl-cpu": cl.device_type.CPU}[backend]
        devices = [
            d
            for p in cl.get_platforms()
            for d in p.get_devices(kind)
            if d.double_fp_config and "cl_khr_fp64" in d.extensions.split()
        ]
        if index < 0 or index >= len(devices):
            raise RuntimeError(f"no FP64 {backend} device at index {index}")
        device = devices[index]
        self.name = device.name
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(
            self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE
        )
        program = cl.Program(
            self.ctx, Path(__file__).with_name("sram.cl").read_text()
        ).build()
        self.kernel = cl.Kernel(program, "transient")
        self.capacity = 0

    def run(self, dv, steps=500):
        """Advance all 12 operations. Return [instance, cycle, node] and work counters."""
        offsets = np.asarray(dv, dtype=np.float64)
        if offsets.ndim != 2 or offsets.shape[1] != 6 or len(offsets) == 0:
            raise ValueError("expected a non-empty matrix with six offsets per row")
        if not np.isfinite(offsets).all() or np.max(np.abs(offsets)) > 0.25:
            raise ValueError("threshold offsets must be finite and within ±250 mV")
        if type(steps) is not int or steps % 20 or not (100 <= steps <= 100000):
            raise ValueError("steps per cycle must be a multiple of 20 in [100,100000]")
        vt = np.ascontiguousarray(0.45 + offsets)
        n = len(vt)
        out = np.empty((n, 12, 4), np.float64)
        counts = np.empty(n, np.int32)
        if self.cuda:
            elapsed = self._cuda_run(vt, steps, out, counts)
        else:
            elapsed = self._cl_run(vt, steps, out, counts)
        if np.any(counts <= 0) or not np.isfinite(out).all():
            raise RuntimeError("nonconverged or nonfinite trajectory")
        return out, {"kernel_s": elapsed, "newton_evaluations": int(counts.sum())}

    def _cuda_run(self, vt, steps, out, counts):
        import cupy as cp

        n = len(vt)
        with self.device:
            if self.capacity < n:
                buffers = [cp.empty(a.shape, a.dtype) for a in (vt, out, counts)]
                self.vt, self.out, self.counts = buffers
                self.capacity = n
            self.vt[:n].set(vt)
            start, stop = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            self.kernel(
                ((n + 63) // 64,),
                (64,),
                (self.vt, np.int32(steps), self.out, self.counts, np.int32(n)),
            )
            stop.record()
            self.out[:n].get(out=out)
            self.counts[:n].get(out=counts)
            stop.synchronize()
            return cp.cuda.get_elapsed_time(start, stop) * 1e-3

    def _cl_run(self, vt, steps, out, counts):
        import pyopencl as cl

        n = len(vt)
        if self.capacity < n:
            f = cl.mem_flags
            buffers = (
                cl.Buffer(self.ctx, f.READ_ONLY, vt.nbytes),
                cl.Buffer(self.ctx, f.WRITE_ONLY, out.nbytes),
                cl.Buffer(self.ctx, f.WRITE_ONLY, counts.nbytes),
            )
            self.vt, self.out, self.counts = buffers
            self.capacity = n
        upload = cl.enqueue_copy(self.queue, self.vt, vt, is_blocking=False)
        event = self.kernel(
            self.queue,
            (n,),
            None,
            self.vt,
            np.int32(steps),
            self.out,
            self.counts,
            np.int32(n),
        )
        samples = cl.enqueue_copy(self.queue, out, self.out, is_blocking=False)
        cl.enqueue_copy(self.queue, counts, self.counts)
        upload.wait()
        samples.wait()
        return (event.profile.end - event.profile.start) * 1e-9


def benchmark(a):
    from .reference import reference

    if (
        not 0 <= a.check <= a.batch
        or a.batch < 1
        or a.repeat < 1
        or not 0 <= a.sigma <= 0.05
    ):
        raise ValueError("invalid sweep size, reference count or sigma")
    dv = np.random.default_rng(a.seed).normal(0, a.sigma, (a.batch, 6))
    dv[0] = 0.0
    t = time.perf_counter()
    sim = Simulator(a.backend, a.device)
    first, _ = sim.run(dv, a.steps)
    cold = time.perf_counter() - t
    warm = []
    kernels = []
    for _ in range(a.repeat):
        t = time.perf_counter()
        out, stats = sim.run(dv, a.steps)
        warm.append(time.perf_counter() - t)
        kernels.append(stats["kernel_s"])
        if not np.array_equal(first, out):
            raise RuntimeError("nondeterministic repeated trajectory")
    report = {
        "device": sim.name,
        "backend": a.backend,
        "cells": a.batch,
        "timestep_ps": 1000 / a.steps,
        "model": "isolated 6T, Level 1",
        "samples": int(out.size),
        "cold_s": cold,
        "median_warm_s": float(np.median(warm)),
        "median_kernel_s": float(np.median(kernels)),
        "newton_evaluations": stats["newton_evaluations"],
        "ngspice_cells": a.check,
    }
    if a.check:
        truth = np.stack([reference(d, a.ngspice) for d in dv[: a.check]])
        err = np.abs(out[: a.check] - truth)
        report.update(
            max_sample_error_v=float(err.max()),
            rms_sample_error_v=float(np.sqrt(np.mean(err**2))),
            logic_agrees=bool(
                np.array_equal(truth[:, :, :2] >= 0.9, out[: a.check, :, :2] >= 0.9)
            ),
        )
        if err.max() > 1e-4 or not report["logic_agrees"]:
            raise RuntimeError(f"reference comparison failed {report}")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("gpu", "opencl-cpu", "cuda"), default="gpu")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--steps", type=int, default=500, help="steps per 1 ns cycle")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument(
        "--sigma", type=float, default=0.02, help="threshold std. deviation in V"
    )
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--check",
        type=int,
        default=0,
        help="number of lanes to check with CPU ngspice 47",
    )
    p.add_argument("--ngspice", default="ngspice")
    print(json.dumps(benchmark(p.parse_args()), indent=2))


if __name__ == "__main__":
    main()
