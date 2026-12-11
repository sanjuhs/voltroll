import os
import shutil
import subprocess

import numpy as np
import pytest

from voltroll.reference import reference
from voltroll.sram import Simulator


@pytest.fixture(scope="module")
def sim():
    backend = os.environ.get("VOLTROLL_TEST_SRAM", "opencl-cpu")
    if "VOLTROLL_TEST_SRAM" not in os.environ:
        cl = pytest.importorskip("pyopencl")
        try:
            if not any(
                d.double_fp_config and "cl_khr_fp64" in d.extensions.split()
                for p in cl.get_platforms()
                for d in p.get_devices(cl.device_type.CPU)
            ):
                pytest.skip("No FP64 OpenCL CPU device")
        except cl.LogicError:
            pytest.skip("Missing ICD")
    return Simulator(backend)


def test_persistent_state_and_reuse(sim):
    offsets = np.zeros((69, 6))
    offsets[0, 0] = 0.05
    full, stats = sim.run(offsets)
    assert full.shape == (69, 12, 4) and stats["newton_evaluations"] > 69 * 12 * 500
    assert not np.array_equal(full[0], full[1])
    assert np.all(full[:, :4, 0] < 0.5)
    assert np.all(full[:, 4:8, 0] > 1.3)
    assert np.all(full[:, 8:10, 0] < 0.5)
    assert np.all(full[:, 10:, 0] > 1.3)
    np.testing.assert_array_equal(full[:2], sim.run(offsets[:2])[0])
    np.testing.assert_allclose(full[1, 1], [0.3383738, 1.8, 1.71900716, 1.8], atol=1e-6)
    finer, _ = sim.run(offsets[:2], steps=1000)
    np.testing.assert_allclose(full[:2], finer, atol=5e-7, rtol=0)


def test_sweep_reference(sim):
    if not shutil.which("ngspice") or "ngspice-47" not in subprocess.check_output(
        ["ngspice", "--version"], text=True, stderr=subprocess.STDOUT
    ):
        pytest.skip("ngspice-47 required for independent measurement")
    offsets = np.random.default_rng(42).normal(0, 0.02, (4, 6))
    result, _ = sim.run(offsets)
    for row, actual in zip(offsets, result):
        np.testing.assert_allclose(actual, reference(row), atol=1e-5, rtol=0)


def test_invalid(sim):
    for offsets in ([], [1, 2], [[0] * 7], [[np.nan] * 6], [[1.0] * 6]):
        with pytest.raises(ValueError):
            sim.run(offsets)
    for steps in (0, 1, 200.5, 333, 100020):
        with pytest.raises(ValueError):
            sim.run([[0] * 6], steps)
