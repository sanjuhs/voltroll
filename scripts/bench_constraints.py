"""Differential FP64 assembly benchmark on synthetic ideal-source MNA systems."""

import argparse
import json
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from voltroll.constraints import ConstraintPlan, backward_error

# Each trial has a different matrix and RHS. Reuse the same pattern within a batch.
CASES = ((9, 1), (96, 16), (2496, 1), (2496, 32), (12288, 8))


def synthetic(sources, batch):
    """Return banded nonsymmetric examples with shared parents and known solutions."""
    if sources < 1 or batch < 1:
        raise ValueError("positive source and batch counts required")
    rng = np.random.default_rng(317 + sources)
    n = sources
    indices = np.arange(n)
    parents = (indices // 4) * 4
    conductance = sparse.diags(
        [-0.001 * np.ones(n - 1), 0.005 * np.ones(n), -0.0008 * np.ones(n - 1)],
        [-1, 0, 1],
        shape=(n, n),
        format="csc",
    )
    eye = sparse.eye(n, format="csc")
    incidence = sparse.csc_matrix((np.ones(n), (parents, indices)), shape=(n, n))
    base = sparse.bmat(
        [
            [conductance, -0.0003 * eye, incidence],
            [0.0001 * eye, 0.0002 * conductance, -eye],
            [incidence.T, -eye, None],
        ],
        format="csc",
    )
    base.sort_indices()
    cols = np.repeat(np.arange(3 * n), np.diff(base.indptr))
    varying = np.flatnonzero((base.indices < 2 * n) & (cols < 2 * n))
    systems, expected = [], []
    for _ in range(batch):
        a = base.copy()
        a.data[varying] *= rng.uniform(0.95, 1.05, len(varying))
        v = rng.uniform(0.1, 1.7, n)
        x = np.r_[v, v[parents] - rng.normal(0, 0.02, n), rng.normal(0, 0.0002, n)]
        systems.append((a, a @ x))
        expected.append(x)
    return systems, expected


def resident(plan, packed, repeats):
    """Measure repeated device launches with transfers outside CUDA events."""
    import cupy as cp

    src = cp.asarray(packed)
    out = cp.empty((len(packed), plan.size), dtype=cp.float64)
    plan.compute.launch(src, out)
    begin, end = cp.cuda.Event(), cp.cuda.Event()
    begin.record()
    for _ in range(repeats):
        plan.compute.launch(src, out)
    end.record()
    end.synchronize()
    return cp.asnumpy(out), cp.cuda.get_elapsed_time(begin, end) / repeats


def compare(actual, expected):
    if len(actual) != len(expected):
        raise AssertionError("lost batch elements")
    worst = 0.0
    for (a, b), (orig, rhs) in zip(actual, expected):
        np.testing.assert_array_equal(a.indptr, orig.indptr)
        np.testing.assert_array_equal(a.indices, orig.indices)
        for x, y in ((a.data, orig.data), (b, rhs)):
            np.testing.assert_allclose(x, y, rtol=1e-13, atol=1e-15, equal_nan=False)
            worst = max(worst, float(np.max(np.abs(x - y))))
    return worst


def run_case(sources, batch, backend, repeats):
    systems, truth = synthetic(sources, batch)
    sample = systems[0][0]
    reference = ConstraintPlan(sample)
    if len(reference.k) != sources or reference.m != sources:
        raise AssertionError("incorrect constraint count")
    start = time.perf_counter()
    candidate = ConstraintPlan(
        sample, np.column_stack((reference.p, reference.g, reference.k)), backend
    )
    first = candidate.assemble_many(systems)
    cold_ms = 1000 * (time.perf_counter() - start)
    baseline = reference.assemble_many(systems)
    assembly_error = compare(first, baseline)
    cpu_ms, test_ms = [], []
    for j in range(repeats):
        for plan, samples in [(reference, cpu_ms), (candidate, test_ms)][
            :: (-1 if j % 2 else 1)
        ]:
            start = time.perf_counter()
            output = plan.assemble_many(systems)
            samples.append(1000 * (time.perf_counter() - start))
            if plan is candidate:
                assembly_error = max(assembly_error, compare(output, baseline))
    timing = {
        "numpy_ms": float(np.median(cpu_ms)),
        "backend_ms": float(np.median(test_ms)),
        "setup_and_first_ms": cold_ms,
    }
    if backend == "cuda":
        packed = candidate.pack(systems)
        result, kernel_ms = resident(candidate, packed, max(20, repeats))
        np.testing.assert_allclose(
            result, reference.compute(packed), rtol=1e-13, atol=1e-15, equal_nan=False
        )
        timing["resident_ms"] = kernel_ms
    # Independent full CPU solve and known solutions guard sign/index mistakes.
    # These checks are outside all timed regions.
    solved = candidate.solve_many(systems)
    delta, error = 0.0, 0.0
    for (a, b), x, known in zip(systems, solved, truth):
        full = splu(a).solve(b)
        np.testing.assert_allclose(x, full, rtol=1e-10, atol=1e-12, equal_nan=False)
        np.testing.assert_allclose(x, known, rtol=1e-10, atol=1e-12, equal_nan=False)
        delta = max(delta, float(np.max(np.abs(x - full))))
        error = max(error, backward_error(a, b, x))
    return candidate.device, {
        "sources": sources,
        "batch": batch,
        "n": reference.n,
        "reduced_n": reference.m,
        "outputs": candidate.size * batch,
        **{key: round(value, 6) for key, value in timing.items()},
        "max_assembly_diff": assembly_error,
        "max_solution_diff": delta,
        "max_backward_error": error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("cuda", "numpy", "opencl-cpu"), default="cuda"
    )
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeats required")
    rows = []
    for n, batch in CASES:
        device, row = run_case(n, batch, args.backend, args.repeats)
        rows.append(row)
    print(
        json.dumps(
            {
                "benchmark": "synthetic_constraint_assembly_fp64",
                "device": device,
                "backend": args.backend,
                "repeats": args.repeats,
                "validated_systems": sum(v["batch"] for v in rows),
                "cases": rows,
            },
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
