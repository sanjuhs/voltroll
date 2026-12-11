import json
import os

import numpy as np
import pytest

from voltroll.hpwl import CUDAHPWL, Netlist, cpu_hpwl, main


def scalar(netlist, xy):
    result = []
    for coords in xy.tolist():
        row = []
        for start, end in zip(netlist.offsets, netlist.offsets[1:]):
            width = 0
            for axis in (0, 1):
                values = [
                    coords[netlist.pins[i]][axis] + int(netlist.delta[i, axis])
                    for i in range(start, end)
                ]
                width += max(values) - min(values)
            row.append(width)
        result.append(row)
    return np.asarray(result, dtype=np.int64)


def fixtures():
    lo, hi = -(2**31), 2**31 - 1
    yield (
        Netlist([0, 2], [0, 1], [[lo, hi], [hi, lo]]),
        np.array([[[lo, hi], [hi, lo]]]),
    )
    rng = np.random.default_rng(3812)
    for degrees in (
        [1],
        [2, 1],
        [16] * 32,
        [17] * 33,
        [1] * 31 + [65] * 5,
        [1, 2, 15, 16, 17, 31, 32, 33, 129, 1025],
    ):
        offsets = np.r_[0, np.cumsum(degrees)]
        pins = rng.integers(0, 17, sum(degrees))
        shifts = rng.integers(-100, 100, (len(pins), 2))
        for xy in (
            rng.integers(-200, 300, (5, 17, 2)),
            np.zeros((11, 17, 2), dtype=int),
        ):
            yield Netlist(offsets, pins, shifts), xy


def test_cpu_exact_and_translation():
    for netlist, xy in fixtures():
        expected = scalar(netlist, xy)
        actual = cpu_hpwl(netlist, xy)
        assert actual.dtype == np.int64
        np.testing.assert_array_equal(actual, expected)
        if len(xy) > 1:
            np.testing.assert_array_equal(cpu_hpwl(netlist, xy + [791, -417]), expected)
        else:
            assert actual[0, 0] == 4 * (2**32 - 1)


def test_cuda_exact_and_reuse():
    if os.getenv("VOLTROLL_TEST_CUDA") != "1":
        cp = pytest.importorskip("cupy")
        try:
            if cp.cuda.runtime.getDeviceCount() < 1:
                pytest.skip("No CUDA device")
        except cp.cuda.runtime.CUDARuntimeError as exc:
            pytest.skip(str(exc))
    for netlist, xy in fixtures():
        score = CUDAHPWL(netlist)
        expected = scalar(netlist, xy)
        np.testing.assert_array_equal(score(xy), expected)
        np.testing.assert_array_equal(score(xy[::-1]), expected[::-1])


@pytest.mark.parametrize(
    ("offsets", "pins", "shifts"),
    [
        ([1, 2], [0, 1], None),
        ([0, 1], [0, 1], None),
        ([0, 2, 1], [0], None),
        ([0, 0, 1], [0], None),
        ([0, 1], [-1], None),
        ([0, 1], [2**31], None),
        ([0, 1], [0], [[1]]),
        ([0, 1], [0], [[1.0, 2.0]]),
        ([0], [], None),
    ],
)
def test_invalid_csr(offsets, pins, shifts):
    with pytest.raises(ValueError):
        Netlist(offsets, pins, shifts)


def test_invalid_placements():
    netlist = Netlist([0, 2], [0, 1])
    for xy in (
        [[1, 2], [3, 4]],
        [[[0, 2]]],
        [[[0, 1], [0, 2**31]]],
        [[[0.5, 1], [2, 3]]],
    ):
        with pytest.raises(ValueError):
            cpu_hpwl(netlist, xy)


@pytest.mark.parametrize("with_shifts", [True, False])
def test_archive(tmp_path, capsys, with_shifts):
    path = tmp_path / "sample.npz"
    extra = {"pin_offsets": [[-2, 0], [3, 4], [4, 5]]} if with_shifts else {}
    np.savez(
        path,
        net_offsets=[0, 2, 3],
        pin_cells=[0, 1, 1],
        placements=[[[0, 0], [10, 20]], [[4, 10], [4, 10]]],
        **extra,
    )
    main([str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report["hpwl_dbu"] == ([39, 9] if with_shifts else [30, 0])
