"""Check CuPy gather schedules against independent dense and sparse controls."""

import runpy
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy.sparse")

from voltroll.constraints import ConstraintPlan, _gather_maps

_bench = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/bench_constraints.py")
)
synthetic = _bench["synthetic"]
run_case = _bench["run_case"]
compare = _bench["compare"]


@pytest.fixture(scope="module")
def cuda():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA driver unavailable: {exc}")
    return cp


@pytest.mark.parametrize("sources,batch", [(1, 1), (7, 13), (128, 3), (257, 2)])
def test_stable_gather_schedule(sources, batch):
    systems, expected = synthetic(sources, batch)
    p = ConstraintPlan(systems[0][0])
    inputs = p.pack(systems)
    ptr, left, right = _gather_maps(p, inputs.shape[1])
    assert ptr.dtype == left.dtype == right.dtype == np.int32
    # Independent segmented gather including duplicate destination slots.
    output = np.add.reduceat(inputs[:, left] * inputs[:, right], ptr[:-1], axis=1)
    np.testing.assert_allclose(output, p.compute(inputs), atol=1e-15, rtol=1e-13)
    np.testing.assert_allclose(p.solve_many(systems), expected, atol=1e-12, rtol=1e-10)
    assert p.m == sources
    with pytest.raises(OverflowError):
        _gather_maps(p, 2**31)


def test_benchmark_rejects_discrepancy():
    systems, _ = synthetic(5, 3)
    p = ConstraintPlan(systems[0][0])
    expected = p.assemble_many(systems)
    got = p.assemble_many(systems)
    got[-1][1][-1] += 1e-7
    with pytest.raises(AssertionError):
        compare(got, expected)
    with pytest.raises(AssertionError):
        compare(got[:-1], expected)


@pytest.mark.parametrize("sources,batch", [(1, 1), (7, 13), (256, 3), (2496, 8)])
def test_cupy_differential(cuda, sources, batch):
    _, result = run_case(sources, batch, "cuda", 2)
    assert result["n"] - result["reduced_n"] == 2 * sources
    assert result["max_backward_error"] <= 1e-10
    assert result["max_assembly_diff"] <= 1e-13
    assert result["max_solution_diff"] <= 1e-10
    assert result["resident_ms"] >= 0


def test_cupy_buffer_guards(cuda):
    systems, _ = synthetic(4, 2)
    p = ConstraintPlan(systems[0][0], backend="cuda")
    src = cuda.asarray(p.pack(systems))
    dst = cuda.empty((len(systems), p.size))
    for inp, out in (
        (src.astype(cuda.float32), dst),
        (src[:, ::-1], dst),
        (src, dst[:1]),
        (src[:1], src[:1, : p.size]),
        (src, dst[:, :-1]),
    ):
        with pytest.raises(ValueError):
            p.compute.launch(inp, out)
