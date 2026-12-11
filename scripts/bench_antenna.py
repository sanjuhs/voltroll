"""CUDA differential benchmark using synthetic pre-extracted area tables."""

import json
from statistics import median
from time import perf_counter

import numpy as np

from voltroll.antenna import EXCEEDS, MERGED, NO_GATE, WITHIN, CUDAQuery, cpu, prepare


def verify(plan, expected=None):
    reference = cpu(plan)
    if expected is not None:
        np.testing.assert_array_equal(reference.status, expected)
    gpu = CUDAQuery(plan)
    for _ in range(2):
        for arr, truth in zip(gpu.run(), reference):
            np.testing.assert_array_equal(arr, truth)
    return reference, gpu


def milliseconds(fn, repeat=5):
    samples = []
    for _ in range(repeat):
        start = perf_counter()
        fn()
        samples.append(1000 * (perf_counter() - start))
    return round(median(samples), 4)


def main():
    import cupy as cp

    # Catch boundary errors, double-counting in cycles, and integer-to-float loss.
    verify(
        prepare([2, 2, 0, 2**53], [[3, 4, 7, 3 * 2**52 + 1]], [[3, 2]]),
        [[WITHIN, EXCEEDS, NO_GATE, EXCEEDS]],
    )
    verify(
        prepare(
            [2, 0, 1],
            [[6, 1, 5], [3, 5, 1], [6, 3, 1]],
            [[3, 1]] * 3,
            [(2, 1, 2), (1, 0, 1), (2, 2, 0), (1, 1, 0)],
        ),
        [
            [WITHIN, NO_GATE, EXCEEDS],
            [EXCEEDS, MERGED, WITHIN],
            [EXCEEDS, MERGED, MERGED],
        ],
    )
    rng = np.random.default_rng(7301)
    n, stages = 131_072, 6
    gate = rng.integers(0, 4096, n)
    gate[::8] = 0
    limits = np.array([[50, 1], [3, 1], [75, 1], [3, 1], [400, 1], [6, 1]])
    conductor = rng.integers(0, 4096, (stages, n)) * limits[:, :1]
    merges = rng.integers(0, n, (8192, 3))
    merges[:, 0] %= stages
    summary = {"cases": 4, "stage_net_pairs": 2 * n * stages + 13, "parity": True}
    stream = cp.cuda.get_current_stream()
    for key, edges in [("individual", None), ("merged", merges)]:
        start = perf_counter()
        plan = prepare(gate, conductor, limits, edges)
        prep_ms = 1000 * (perf_counter() - start)
        result, gpu = verify(plan)

        def kernel(query=gpu):
            query.launch()
            stream.synchronize()

        def full(data=plan):
            return CUDAQuery(data).run()

        # Warm the disk/memory compilation cache before timing new allocations.
        for a, b in zip(full(), result):
            np.testing.assert_array_equal(a, b)
        summary[key] = {
            "exceeds": int((result.status == EXCEEDS).sum()),
            "no_gate": int((result.status == NO_GATE).sum()),
            "merged": int((result.status == MERGED).sum()),
            "prepare_ms": round(prep_ms, 4),
            "cpu_ms": milliseconds(lambda data=plan: cpu(data)),
            "cuda_resident_ms": milliseconds(kernel),
            "cuda_transfer_ms": milliseconds(full),
        }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
