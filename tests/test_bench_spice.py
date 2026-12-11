"""Suite integrity checks without a PDK or a simulator dependency."""

import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path

import pytest

from scripts import bench_spice as suite


def test_plan_is_balanced_and_deterministic():
    cases = list(suite.cases())
    assert len(cases) == 18
    assert len({(r["family"], r["corner"]) for r in cases}) == 18
    assert Counter(r["first"] for r in cases) == {"stock": 9, "staged": 9}
    assert Counter(r["sigma_mv"] for r in cases) == {0: 6, 10: 6, 20: 6}
    for case in cases:
        pex, stimulus, fets, stop = suite.generate(case)
        assert (pex, stimulus, fets, stop) == suite.generate(case)
        assert sum(line.startswith("X") for line in pex.splitlines()) == fets
        assert pex.count("Voff") == (fets if case["sigma_mv"] else 0)
        assert sum(line.startswith(".meas") for line in stimulus) == 5
        assert suite.dimensions(pex)


def test_balanced_crossover():
    plan = list(suite.run_plan())
    assert len(plan) == 36
    for case in suite.cases():
        orders = [
            r["first"]
            for r in plan
            if (r["family"], r["corner"]) == (case["family"], case["corner"])
        ]
        assert len(orders) == 2 and set(orders) == {"stock", "staged"}


def test_grid_rejects_damaged_trace(tmp_path):
    path = tmp_path / "test.raw"
    header = b"Variables:\n0 time time\n1 v(y) voltage\nBinary:\n"
    data = struct.pack("6d", 0, 1, 1e-12, 2, 2e-12, 3)
    path.write_bytes(header + data)
    suite._check_grid(path, {"vectors": 2}, 2)
    for broken in (
        header + data[:-16],
        header + struct.pack("6d", 0, 1, 0, 2, 2e-12, 3),
        header.replace(b"v(y)", b"time") + data,
    ):
        path.write_bytes(broken)
        with pytest.raises(ValueError):
            suite._check_grid(path, {"vectors": 2}, 2)


@pytest.mark.parametrize("failure", ["probe", "exit", "signal", "waveform"])
def test_bad_case_has_no_speed_ratio(monkeypatch, tmp_path, failure):
    def simulate(folder, deck, stop, record):
        if folder.name == "stock" and failure == "exit":
            raise RuntimeError("solver failure")
        record.update(
            seconds=1.0,
            vectors=4,
            points=100,
            waveform_sha256=folder.name if failure == "waveform" else "x",
            measures={"y1": folder.name if failure == "signal" else 0.0},
        )

    def specialize(deck, folder):
        if failure == "probe":
            raise ValueError("failed probe")
        return deck

    monkeypatch.setattr(suite, "_simulate", simulate)
    monkeypatch.setattr(suite, "specialize", specialize)
    row = suite.run_case(next(suite.cases()), tmp_path / "unused", tmp_path)
    assert not row["equal"]
    assert "ratio" not in row
    assert suite.summarize([row])["failed"] == 1
    assert "ratio_of_sums" not in suite.summarize([row])


def test_published_fixture_receipt():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "benchmarks/spice-suite.json").read_text())
    plan = list(suite.run_plan())
    assert report["library_sha256"] == suite._SHA
    assert suite.summarize(report["rows"]) == report["summary"]
    for row, case in zip(report["rows"], plan, strict=True):
        assert all(row[k] == v for k, v in case.items())
        pex, stimulus, fets, stop = suite.generate(case)
        assert (
            hashlib.sha256((pex + "\n".join(stimulus)).encode()).hexdigest()
            == row["fixture_sha256"]
        )
        assert row["fets"] == fets and row["stop_ps"] == stop
        if row["equal"]:
            a, b = row["stock"], row["staged"]
            assert a["exit_code"] == b["exit_code"] == 0
            assert a["measures"] == b["measures"]
            assert set(a["measures"]) == {f"y{i}" for i in range(1, 6)}
            assert all(math.isfinite(x) for x in a["measures"].values())
            assert a["points"] == b["points"] and a["points"] > 1
            assert a["vectors"] == b["vectors"] and a["vectors"] > 1
            assert len(a["waveform_sha256"]) == 64
            assert a["waveform_sha256"] == b["waveform_sha256"]
            assert (
                row["probe_stage_s"] > 0
                and row["candidate_s"] == row["probe_stage_s"] + b["seconds"]
            )
            assert row["ratio"] == a["seconds"] / row["candidate_s"]
    assert len(plan) == 36


def test_failed_pair_invalidates_summary():
    rows = [{**case, "equal": True} for case in suite.run_plan()]
    rows[10]["equal"] = False
    result = suite.summarize(rows)
    assert result["pairs"] == 36 and result["failed"] == 1
    assert result["matched"] == 35 and "ratio_of_sums" not in result
