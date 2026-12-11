"""Regression checks for the paired ngspice initial-condition experiment."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts import bench_rows as bench


def test_public_fixture_retains_all_initial_conditions(tmp_path):
    library = tmp_path / "slim.lib"
    library.touch()
    text = bench.fixture(tmp_path, library, 4)
    assert text.count(".ic ") == 16
    assert text.count("Vtv3mis_") == 96
    assert ".temp 125" in text and ".tran 1p 60p" in text
    assert f'.lib "{library}" ss' in text


def test_phases_must_be_unique_and_finite():
    log = (
        "Total analysis time (seconds) = 4.75\nMatrix load time = 0.25\n"
        "Subckt and Param expansion time = 0.75\nNetlist loading time = 0.01\n"
    )
    assert bench.phases(log)["all_matrix_load_s"] == 0.25
    for bad in ["", log + log, log.replace("4.75", "nan"), log.replace("0.25", "-1")]:
        with pytest.raises(ValueError):
            bench.phases(bad)


@pytest.mark.parametrize(
    "problem", [None, "failure", "waveform", "iterations", "sample"]
)
def test_alternate_order_and_no_ratio_on_failure(tmp_path, monkeypatch, problem):
    observed = []

    def fake(executable, text, folder, timeout):
        observed.append((executable, text))
        if problem == "failure" and executable == "rows":
            raise subprocess.TimeoutExpired("ngspice", timeout)
        different = executable == "rows"
        return {
            "wall_s": 1 if different else 2,
            "waveform_sha256": "b" if different and problem == "waveform" else "a",
            "iterations": 10 if different and problem == "iterations" else 12,
            "sample_v": 1.7 if different and problem == "sample" else 1.6,
            "accepted": 20,
            "rejected": 0,
            "equations": 35,
            "total_nnz": 120,
            "vectors": 15,
            "points": 20,
        }

    monkeypatch.setattr(bench, "single", fake)
    monkeypatch.setattr(bench, "fixture", lambda *args: "one identical deck")
    report = bench.run_size(
        tmp_path, tmp_path / "lib", 4, {"stock": "stock", "rows": "rows"}, 2, 1
    )
    assert [x[0] for x in observed] == ["stock", "rows", "rows", "stock"]
    assert {x[1] for x in observed} == {"one identical deck"}
    assert report["equal"] is (problem is None)
    assert report.get("ratio") == (2.0 if problem is None else None)


def test_published_row_fixture(tmp_path):
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "benchmarks/rows.json").read_text())
    assert report["pdk_sha256"] == bench._SHA
    assert len(set(report["ngspice_sha256"].values())) == 2
    assert set(report["models"]) == bench.MODELS
    assert report["complete"]
    cases = report["cases"]
    assert [r["size"] for r in cases] == list(bench.SIZES)
    assert report["all_equal"] == all(c["equal"] for c in cases)
    lib = tmp_path / "slim.lib"
    lib.touch()
    for row in cases:
        text = bench.fixture(tmp_path, lib, row["size"])
        sha = hashlib.sha256(
            text.replace(str(lib), "SELECTED_LIBRARY").encode()
        ).hexdigest()
        assert sha == row["deck_sha256"]
        runs = row["runs"]
        assert len(runs) == report["pairs"] * 2
        assert row["equal"] == all(bench.equivalent(runs[0], r) for r in runs)
        if not row["equal"]:
            assert "ratio" not in row
            continue
        for r in runs:
            assert r["wall_s"] > 0 and r["accepted"] == r["points"]
            assert len(r["waveform_sha256"]) == 64
            assert r["all_matrix_load_s"] >= 0 and r["all_analysis_s"] > 0
