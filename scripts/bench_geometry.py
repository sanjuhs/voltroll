"""Synthetic spacing benchmark. Require row parity for every timed query."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
from klayout import db

from voltroll.geometry import CUDAQuery, Index, OpenCLQuery, cpu_query


def direct(index, gap):
    """Small all-pairs oracle with Python-integer arithmetic and no tree."""
    boxes = index.boxes.tolist()
    n = len(boxes)
    result = np.empty((n, 2), dtype=np.int32)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        count, first = 0, n
        for j in range(i + 1, n):
            if index.owner[i] == index.owner[j]:
                continue
            u, v, w, z = boxes[j]
            dx = max(0, x0 - w, u - x1)
            dy = max(0, y0 - z, v - y1)
            if dx * dx + dy * dy < gap * gap:
                count += 1
                first = min(first, j)
        result[i] = count, first
    return result


def random_cases(seed=1802):
    lo, hi = -(2**31), 2**31 - 1
    yield (
        Index.build(
            [
                (lo, lo, lo + 1, lo + 1),
                (hi - 1, hi - 1, hi, hi),
                (-2, lo, 0, hi),
                (5, lo + 2, 7, hi),
            ],
            [0, 1, 2, 3],
        ),
        hi,
    )
    diagonal = Index.build([(-2, -2, 0, 0), (3, 4, 5, 6)], [0, 1])
    yield diagonal, 5
    yield diagonal, 6
    rng = np.random.default_rng(seed)
    for n in (1, 15, 16, 17, 31, 32, 33, 65, 127, 128, 129, 255, 257, 401):
        for ratio in (1, 5, 17):
            xy = rng.integers((-300 * ratio, -150), (300 * ratio, 150), size=(n, 2))
            b = np.c_[xy, xy + rng.integers(1, 100, size=(n, 2))]
            b[0] = [-300 * ratio, 0, 300 * ratio, 1]
            yield Index.build(b, rng.integers(0, 11, n)), int(rng.integers(1, 100))


def pairs(rows, cols, seed):
    """Each tile has two parallel facing edges and no other close neighbors."""
    rng = np.random.default_rng(seed)
    n = rows * cols
    yy, xx = np.indices((rows, cols)).reshape(2, -1)
    x = (xx - cols // 2) * 256 + rng.integers(0, 16, n)
    y = (yy - rows // 2) * 256 + rng.integers(0, 16, n)
    top = y + rng.integers(10, 70, n)
    end = x + rng.integers(13, 50, n)
    gap = rng.integers(1, 41, n)
    start = end + gap
    boxes = np.vstack(
        [np.c_[x, y, end, top], np.c_[start, y, start + rng.integers(13, 50, n), top]]
    )
    rng.shuffle(boxes)
    return boxes, gap


def benchmark(query, rows, cols, spacing, seed):
    boxes, gaps = pairs(rows, cols, seed)
    expected_count = int(np.count_nonzero(gaps < spacing))
    region = db.Region()
    for box in boxes.tolist():
        region.insert(db.Box(*box))
    t = perf_counter()
    markers = region.isolated_check(spacing).size()
    isolated = perf_counter() - t
    t = perf_counter()
    index = Index.build(boxes, np.arange(len(boxes)))
    packed = perf_counter() - t
    t = perf_counter()
    expected = cpu_query(index, spacing)
    cpu = perf_counter() - t
    if markers != expected_count or int(expected[:, 0].sum()) != expected_count:
        raise RuntimeError("Known gaps, KLayout and CPU pair counts differ")
    timings = []
    for _ in range(6):
        t = perf_counter()
        got = query(index, spacing)
        timings.append(perf_counter() - t)
        np.testing.assert_array_equal(got, expected)

    def ms(t):
        return round(1e3 * t, 4)

    return {
        "grid": [rows, cols],
        "gap_dbu": spacing,
        "rectangles": len(boxes),
        "pairs": expected_count,
        "index_ms": ms(packed),
        "klayout_isolated_ms": ms(isolated),
        "cpu_reference_ms": ms(cpu),
        "device_first_ms": ms(timings[0]),
        "device_median_ms": ms(median(timings[1:])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cuda", "opencl-cpu"], default="cuda")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    t = perf_counter()
    query = (
        CUDAQuery(args.device)
        if args.backend == "cuda"
        else OpenCLQuery("opencl-cpu", args.device)
    )
    setup_ms = round(1e3 * (perf_counter() - t), 3)
    checks = 0
    for index, spacing in random_cases():
        oracle = direct(index, spacing)
        np.testing.assert_array_equal(query(index, spacing), oracle)
        np.testing.assert_array_equal(cpu_query(index, spacing), oracle)
        checks += 1
    workloads = [(13, 31, 11, 365), (71, 113, 27, 966), (143, 251, 19, 123)]
    runs = [benchmark(query, *item) for item in workloads]
    print(
        json.dumps(
            {
                "backend": args.backend,
                "device": query.name,
                "setup_ms": setup_ms,
                "differential_cases": checks,
                "all_rows_equal": True,
                "runs": runs,
            },
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
