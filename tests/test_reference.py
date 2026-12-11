"""The reference is independent of the GPU implementation and optional EDA tools."""

import shutil
import subprocess

import numpy as np
import pytest

from voltroll.reference import _samples, deck, reference


def test_generated_deck():
    circuit = deck([0.0] * 6)
    assert circuit.count(".model ") == 6
    assert circuit.count(".meas tran ") == 48
    assert "v_11_br find v(br) at=11.65n" in circuit
    assert "M4 q wl bl 0" in circuit
    assert "M5 qb wl br 0" in circuit
    assert ".tran 0.5p 12n 0 0.5p uic" in circuit
    for wrong in ([0] * 5, [0] * 7, [np.nan] * 6, [np.inf] * 6):
        with pytest.raises(ValueError):
            deck(wrong)


def test_rejects_untrustworthy_output():
    log = "Using KLU as Direct Linear Solver\n" + "".join(
        f"v_{t}_{node} = 0.42\n" for t in range(12) for node in ("q", "qb", "bl", "br")
    )
    np.testing.assert_array_equal(_samples(log), np.full((12, 4), 0.42))
    for bad in (
        log + "v_0_q = 0\n",
        log.replace("v_2_q = 0.42\n", ""),
        log.replace("0.42", "nan", 1),
        log.replace("0.42", "inf", 1),
    ):
        with pytest.raises(ValueError):
            _samples(bad)
    for bad in (log + "simulation aborted", log.replace("KLU", "Sparse")):
        with pytest.raises(RuntimeError):
            _samples(bad)


def test_stock_klu_reference(monkeypatch):
    exe = shutil.which("ngspice")
    if exe is None:
        pytest.skip("ngspice-47 KLU not installed")
    banner = subprocess.check_output(
        [exe, "--version"], stderr=subprocess.STDOUT, text=True
    )
    if "ngspice-47" not in banner or "KLU" not in banner:
        pytest.skip("ngspice-47 KLU not installed")
    monkeypatch.setenv("VOLTROLL_LINEAR", "/missing/plugin.so")
    result = reference([0.0] * 6)
    assert result.shape == (12, 4)
    np.testing.assert_allclose(result[1], [0.3383738, 1.8, 1.71900716, 1.8], atol=1e-6)
    # Equal n/p pairs and access devices make opposite writes symmetric.
    np.testing.assert_allclose(result[:3], result[4:7, [1, 0, 3, 2]], atol=1e-6, rtol=0)
    np.testing.assert_allclose(result[[3, 7], 2:], [[0, 1.8], [0, 1.8]], atol=1e-6)
