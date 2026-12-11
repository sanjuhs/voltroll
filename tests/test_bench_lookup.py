"""Smoke-test both CLI plans without invoking a simulator."""

import json
import subprocess

import pytest

from scripts import bench_lookup as bench


@pytest.fixture
def run(tmp_path, monkeypatch):
    lib = tmp_path / "full.lib"
    lib.write_text("test library")
    monkeypatch.setattr(bench.b, "_SHA", bench.b.digest(lib))
    for name in ("indexed", "rows"):
        folder = tmp_path / name
        folder.mkdir()
        binary = folder / "ngspice"
        binary.write_text(name)
        binary.chmod(0o700)
    monkeypatch.setattr(
        bench.b, "_stage", lambda lib, c, m, r: (r / "slim.lib").touch()
    )
    monkeypatch.setattr(bench.b, "fixture", lambda root, lib, size: f"{size} {lib}")
    monkeypatch.setattr(bench, "_check_grid", lambda *a: None)
    calls = []

    def single(binary, text, folder, timeout):
        mode = binary.parent.name
        calls.append((mode, text, timeout))
        folder.mkdir()
        (folder / "solver.log").write_text("ok")
        (folder / "all.raw").write_bytes(b"x")
        return {
            "wall_s": 1 if mode == "indexed" else 2,
            "waveform_sha256": "a" * 64,
            "iterations": 12,
            "sample_v": 1.6,
            "accepted": 20,
            "rejected": 0,
            "equations": 35,
            "total_nnz": 120,
            "vectors": 15,
            "points": 20,
        }

    monkeypatch.setattr(bench.b, "single", single)

    def invoke(plan, *args, exitcode=0):
        output = tmp_path / f"{plan}.json"
        cmd = [
            plan,
            "--library",
            str(lib),
            "--rows",
            str(tmp_path / "rows/ngspice"),
            "--output",
            str(output),
        ]
        if plan == "lookup":
            cmd += ["--indexed", str(tmp_path / "indexed/ngspice")]
        assert bench.main([*cmd, *args]) == exitcode
        text = output.read_text()
        assert str(tmp_path) not in text
        return json.loads(text)

    return invoke, calls


def test_lookup_order_and_no_unpaired_claim(run):
    invoke, calls = run
    report = invoke("lookup")
    assert report["passed"] and report["complete"]
    assert [row[0] for row in calls] == ["rows", "indexed", "indexed", "rows"] * 4 + [
        "indexed"
    ]
    assert all(row[2] == 330 for row in calls)
    assert all(row[1].endswith("full.lib") for row in calls[:8])
    assert all(row[1].endswith("slim.lib") for row in calls[8:])
    assert [r["size"] for r in report["cases"]] == [4, 16, 16, 32, 64]
    for i, case in enumerate(report["cases"][:-1]):
        assert len({row[1] for row in calls[4 * i : 4 * i + 4]}) == 1
        assert case["equal"] and case["ratio"] == 2
    last = report["cases"][-1]
    assert last["equal"] is None and "ratio" not in last


@pytest.mark.parametrize(
    "fault", [None, "waveform_sha256", "deck_sha256", "ngspice_sha256"]
)
def test_large_then_lookup_reference(run, tmp_path, fault):
    invoke, calls = run
    large = invoke("large")
    assert [c["size"] for c in large["cases"]] == [48, 64]
    assert all(c["passed"] and "ratio" not in c for c in large["cases"])
    assert [row[2] for row in calls] == [350, 350]
    ref = tmp_path / "large.json"
    if fault:
        target = large if fault == "ngspice_sha256" else large["cases"][1]
        target[fault] = "b" * 64
        ref.write_text(json.dumps(large))
    if fault == "ngspice_sha256":
        with pytest.raises(ValueError, match="incompatible"):
            invoke("lookup", "--large-reference", str(ref))
        assert len(calls) == 2
        return
    report = invoke("lookup", "--large-reference", str(ref), exitcode=int(bool(fault)))
    last = report["cases"][-1]
    assert last["equal"] is (fault is None)
    assert "ratio" not in last and report["passed"] is last["equal"]


@pytest.mark.parametrize("problem", ["timeout", "waveform"])
def test_no_ratio_on_error_or_difference(run, monkeypatch, problem):
    invoke, _ = run
    original = bench.b.single

    def faulty(binary, text, folder, timeout):
        if binary.parent.name == "indexed":
            if problem == "timeout":
                raise subprocess.TimeoutExpired("private command", timeout)
            return {
                **original(binary, text, folder, timeout),
                "waveform_sha256": "b" * 64,
            }
        return original(binary, text, folder, timeout)

    monkeypatch.setattr(bench.b, "single", faulty)
    report = invoke("lookup", exitcode=1)
    assert report["complete"] and not report["passed"]
    assert all(not c["equal"] and "ratio" not in c for c in report["cases"])
    assert "private command" not in str(report)
    if problem == "timeout":
        assert report["cases"][0]["runs"][1]["failure"] == "TimeoutExpired"


def test_reject_same_binary(run, tmp_path):
    invoke, calls = run
    (tmp_path / "indexed/ngspice").write_text("rows")
    with pytest.raises(SystemExit):
        invoke("lookup")
    assert calls == []
