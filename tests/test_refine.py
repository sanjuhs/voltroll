"""Optional integration tests for the native residual-checked KLU plugin."""

import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy.sparse")

from voltroll.constraints import native_solver


@pytest.fixture
def solve():
    path = os.environ.get("VOLTROLL_TEST_REFINE")
    if not path:
        pytest.skip("set VOLTROLL_TEST_REFINE to the compiled refine.so")
    return native_solver(Path(path))


def checked(solve, a, b):
    before = [v.copy() for v in (a.indptr, a.indices, a.data, b)]
    x = solve(a, b)
    np.testing.assert_allclose(
        x, np.linalg.solve(a.toarray(), b), rtol=1e-9, atol=1e-13
    )
    scale = abs(a) @ abs(x) + abs(b)
    assert np.all(abs(b - a @ x) <= 1e-16 + 1e-10 * scale)
    for old, current in zip(before, (a.indptr, a.indices, a.data, b)):
        np.testing.assert_array_equal(old, current)


def test_reuse_correction_refactor_and_small_rhs(solve, capfd):
    # Start and end with another pattern to flush the thread-local statistics.
    solve(sp.eye(1, format="csc"), np.ones(1))
    capfd.readouterr()
    a = sp.csc_matrix([[4.0, -1.0], [2.0, 5.0]])
    b = np.array([1.0, 2.0])
    checked(solve, a, b)
    checked(solve, a, -b)
    a.data[0] += 1e-4
    checked(solve, a, b)
    a.data[0] *= 100
    checked(solve, a, b)
    checked(solve, a, b * 1e-20)
    solve(sp.eye(1, format="csc"), np.ones(1))
    assert "voltroll_reuse reused=2 fresh=3" in capfd.readouterr().err


def test_changed_pattern_and_stiff_nonsymmetric_mna(solve):
    # Two different nonzero patterns have identical dimension and nnz.
    a = sp.csc_matrix([[1e-3, -1e-5, 1.0], [3e-5, 2e-3, 0.0], [1.0, 0.0, 0.0]])
    b = np.array([0.02, 0.005, 1.8])
    checked(solve, a, b)
    checked(solve, sp.csc_matrix(a.toarray()[::-1, ::-1]), b)
    checked(solve, a, b)


def test_singular_refactor_then_recovery(solve):
    a = sp.csc_matrix([[3.0, 1.0], [2.0, 4.0]])
    b = np.array([1.0, 3.0])
    checked(solve, a, b)
    singular = sp.csc_matrix([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(ArithmeticError):
        solve(singular, b)
    checked(solve, a, -b)
    with pytest.raises(ArithmeticError):
        solve(singular, np.zeros_like(b))
    checked(solve, a, b)
