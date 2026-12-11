"""Tests for elimination of ideal source terms in Newton systems."""

import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy.sparse")

from voltroll.constraints import (
    ConstraintPlan,
    backward_error,
    benchmark,
    find_pairs,
    native_solver,
    read_capture,
)


def fixture(seed=1, count=15):
    """Nonsymmetric MNA with shared positive nodes and coupled gate rows."""
    rng = np.random.default_rng(seed)
    n = count + 5
    stamp = sp.csc_matrix(
        (
            np.r_[np.ones(count), -np.ones(count)],
            (
                np.r_[np.arange(count) % 5, 5 + np.arange(count)],
                np.tile(np.arange(count), 2),
            ),
        ),
        shape=(n, count),
    )
    a = sp.random(n, n, density=0.15, random_state=seed, format="csc") + sp.eye(n) * 5
    a = sp.bmat([[a, stamp], [stamp.T, None]], format="csc")
    x = rng.uniform(-1, 1, size=n + count)
    b = a @ x
    return a, b, x


def test_assembly_reuses_pattern_with_changed_inputs():
    a, b, x = fixture()
    plan = ConstraintPlan(a)
    assert plan.m == 5
    a2 = a.copy()
    a2[3, 3] += 0.25
    x2 = np.roll(x, 1)
    b2 = a2 @ x2
    b2[-1] = 0.0
    systems = [(a, b), (a2, b2)]
    results = plan.solve_many(systems)
    for (m, y), actual in zip(systems, results):
        np.testing.assert_allclose(actual, np.linalg.solve(m.toarray(), y), atol=1e-12)
        assert backward_error(m, y, actual) < 1e-13
    for (m, y), (reduced, c) in zip(systems, plan.assemble_many(systems)):
        t = np.eye(plan.n)[:, plan.keep]
        t[plan.g] = t[plan.p]
        d = np.zeros(plan.n)
        d[plan.g] = -y[plan.k]
        np.testing.assert_allclose(reduced.toarray(), t.T @ m @ t, atol=1e-12)
        np.testing.assert_allclose(c, t.T @ (y - m @ d), atol=1e-12)


@pytest.mark.parametrize("kind", ["extra", "coefficient", "nonfinite", "pattern"])
def test_decline_unsupported(kind):
    a, b, _ = fixture()
    triples = find_pairs(a)
    plan = ConstraintPlan(a, triples)
    p, g, k = triples[0]
    if kind == "coefficient":
        a[p, k] = 0.95
    if kind == "extra":
        a = (a + sp.csc_matrix(([0.5], ([k], [g + 1])), shape=a.shape)).tocsc()
    if kind == "nonfinite":
        a.data[0] = np.inf
    if kind == "pattern":
        a[0, 0] = 0
        a.eliminate_zeros()
    with pytest.raises(ValueError):
        plan.assemble_many([(a, b)])
    if kind != "pattern":
        with pytest.raises(ValueError):
            ConstraintPlan(a, triples)


def test_malformed_triples_and_wrong_solution():
    a, b, _ = fixture()
    pairs = find_pairs(a)
    with pytest.raises(ValueError, match="independent"):
        ConstraintPlan(a, pairs + pairs[:1])
    with pytest.raises(ValueError):
        ConstraintPlan(a, [(-1, 1, 2)])
    with pytest.raises(ValueError):
        ConstraintPlan(a, backend="auto")
    plan = ConstraintPlan(a)
    with pytest.raises(ArithmeticError, match="backward"):
        plan.solve_many([(a, b)], solver=lambda m, y: y * 0)
    with pytest.raises(ValueError, match="finite"):
        plan.solve_many([(a, b)], solver=lambda m, y: y * np.nan)


def test_opencl_assembly():
    cl = pytest.importorskip("pyopencl")
    try:
        has_cpu = any(
            "cl_khr_fp64" in d.extensions
            for p in cl.get_platforms()
            for d in p.get_devices(cl.device_type.CPU)
        )
    except cl.LogicError:
        has_cpu = False
    if not has_cpu:
        pytest.skip("needs a CPU OpenCL platform with FP64")
    a, b, _ = fixture()
    a2 = a.copy()
    a2[2, 2] += 0.5
    stats = benchmark([(a, b), (a2, -b)], repeats=1, backend="opencl-cpu")
    assert stats["max_abs_delta"] < 1e-12


def test_capture(tmp_path):
    a, b, _ = fixture()
    data = struct.pack("<4sii", b"MNA1", a.shape[0], a.nnz)
    data += a.indptr.astype("<i4").tobytes() + a.indices.astype("<i4").tobytes()
    data += a.data.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    path = tmp_path / "capture"
    path.write_bytes(data)
    m, y = read_capture(path)
    np.testing.assert_array_equal(m.toarray(), a.toarray())
    np.testing.assert_array_equal(y, b)
    for broken in [data[:-1], data[4:], data[:12] + b"xxxx" + data[16:]]:
        path.write_bytes(broken)
        with pytest.raises(ValueError):
            read_capture(path)


def test_forwarding_backend(tmp_path, monkeypatch):
    """Run the same adapter intended for cuDSS with a small CPU solver."""
    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("C++17 compiler needed")
    src = Path(__file__).resolve().parents[1] / "native"
    for file, name in (
        ("constraint_fold.cpp", "fold.so"),
        ("tests/test_backend.cpp", "test.so"),
    ):
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-fPIC",
                "-shared",
                "-I",
                str(src),
                str(src / file),
                "-ldl",
                "-o",
                str(tmp_path / name),
            ],
            check=True,
        )
    monkeypatch.setenv("VOLTROLL_FOLDED_SOLVER", str(tmp_path / "test.so"))
    monkeypatch.delenv("VR_TEST_INJECT", raising=False)
    a, b, x = fixture()
    # Interleaved currents and voltages are common after node reordering.
    perm = np.random.default_rng(12).permutation(len(b))
    a, b, x = a[perm, :][:, perm].tocsc(), b[perm], x[perm]
    a.sort_indices()
    solver = native_solver(tmp_path / "fold.so")
    np.testing.assert_allclose(solver(a, b), x, atol=1e-12)
    np.testing.assert_allclose(ConstraintPlan(a).solve_many([(a, b)])[0], x, atol=1e-12)
    monkeypatch.setenv("VR_TEST_INJECT", "refuse")
    with pytest.raises(ArithmeticError):
        solver(a, b)


def test_native_adapter():
    path = os.getenv("VOLTROLL_TEST_FOLD")
    if not path:
        pytest.skip("set VOLTROLL_TEST_FOLD to the compiled KLU adapter")
    solver = native_solver(path)
    for count in (1, 100, 1200, 1):
        a, b, x = fixture(count=count)
        np.testing.assert_allclose(solver(a, b), x, atol=1e-10)
        a[0, 0] += 0.1
        np.testing.assert_allclose(solver(a, a @ x), x, atol=1e-10)
        p, _, k = find_pairs(a)[0]
        a[p, k] = 0.99
        with pytest.raises(ArithmeticError):
            solver(a, b)
    with pytest.raises(ArithmeticError):
        solver(sp.eye(3, format="csc"), np.ones(3))
