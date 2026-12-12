import json
import subprocess
from types import SimpleNamespace

import pytest

from voltroll import study, worker


def result(profile):
    return {
        "profile": profile,
        "status": "passed",
        "passed": True,
        "returncode": 0,
        "stages": {"pvt": {"calls": 3, "active_s": 2.1}},
        "container_s": 5 if profile == "stock" else 4,
        "grade_wall_s": 4 if profile == "stock" else 3,
        "cache_hits": 0,
        "accepted": 2 if profile == "gpu" else 0,
        "model_bins_selected": 0,
        "threads": 1,
        "slots": 2,
        "chunk_size": None,
        "speculative_mc": True,
    }


@pytest.mark.parametrize(
    ("label", "flags"),
    [
        ("bench_t1_rom", ["--engine", "xyce", "--threads", "1", "--chunk-size", "4"]),
        (
            "bench_s_f2_sram",
            ["--engine", "ngspice", "--threads", "1", "--speculative-mc"],
        ),
        (
            "bench_t3_adc",
            ["--engine", "ngspice", "--threads", "1", "--chunk-size", "4"],
        ),
        ("bench_f4_cim", ["--engine", "ngspice", "--threads", "2"]),
        ("bench_t5_digital", ["--engine", "ngspice", "--threads", "1"]),
    ],
)
def test_historical(label, flags):
    assert worker.settings("toronto", label, 1, False) == flags


def test_profiles():
    with pytest.raises(ValueError):
        worker.settings("toronto", "unknown", 1, False)
    for mode in ("stock", "indexed", "bins", "gpu"):
        opts = worker.settings(mode, "test", 2, True)
        assert opts[:5] == ["--engine", "ngspice", "--threads", "2", "--speculative-mc"]
        assert ("--plugin" in opts) == (mode == "gpu")
        assert ("--model-bins" in opts) == (mode == "bins")


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"passed": False}, "not_two_passes"),
        ({"returncode": None}, "not_two_passes"),
        ({"cache_hits": 1}, "not_two_passes"),
        ({"accepted": 0}, "unused_gpu"),
        ({"profile": "bins"}, "unused_bins"),
        ({"threads": 2}, "different_schedule"),
        ({"stages": {}}, "different_coverage"),
        ({}, "incomparable_receipts"),
    ],
)
def test_no_unverified_ratios(tmp_path, change, status):
    runs = [result("stock"), {**result("gpu"), **change}]
    assert study.pair(tmp_path, runs) == {"status": status}
    assert "container_s" not in study.totals([{"status": status}], 1)


def test_paired_receipts(tmp_path, monkeypatch):
    runs = [result("stock"), result("gpu")]
    verdict = {"measurements": 4, "different": 1, "equal": False, "verdict": True}
    monkeypatch.setattr(study, "compare", lambda *_: verdict)
    assert study.pair(tmp_path, runs)["status"] == "measurement_mismatch"
    verdict.update(equal=True, different=0)
    matched = study.pair(tmp_path, runs)
    assert matched["container_ratio"] == 1.25
    assert matched["grade_ratio"] == pytest.approx(4 / 3)
    p = {"job": 1, "repeat": 1, "runs": runs, **matched}
    assert "container_s" not in study.totals([p], 2)
    stats = study.totals([p], 1)
    assert stats["container_s"]["ratio"] == 1.25
    assert "1.250×" in study.markdown(
        {"pairs": [p], "image_id": "sha", "summary": stats}
    )


def test_private_mounts(tmp_path, monkeypatch):
    args = SimpleNamespace(
        uid="1001:1001",
        out=tmp_path,
        gpus="device=0",
        image_id="image",
        slots=2,
        threads=1,
        speculative_mc=True,
        timeout=3,
    )
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(subprocess, "run", run)
    r = study.run_one(args, "gpu", "task", tmp_path / "input", tmp_path / "trial")
    assert r["status"] == "invalid_receipt"
    cmd = calls[0]
    assert "--network=none" in cmd and "--read-only" in cmd and "--gpus" in cmd
    assert "--speculative-mc" in cmd and "--pull=never" in cmd
    assert len([s for s in cmd if s.endswith(",readonly")]) == 2
    assert "container_ratio" not in r


def test_timeout_cleanup(tmp_path, monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(subprocess, "run", run)
    assert study._run([], tmp_path / "log", 1)[0] is None
    assert calls[1] == ["docker", "rm", "-f", calls[0][3]]


def inputs(tmp_path):
    repo = tmp_path / "repo"
    for name in (
        "env/schemas.py",
        "grader/true_v3.py",
        "tasks/true_v3_slice.py",
        "tasks/splits/hidden.json",
    ):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "test.py").write_text("test")
    manifest = tmp_path / "list"
    manifest.write_text(json.dumps({"task_id": "task", "submission_dir": "sub"}))
    return [
        str(manifest),
        "--out",
        str(tmp_path / "out"),
        "--grader",
        str(repo),
        "--slots",
        "1",
    ]


def test_driver_order_and_isolation(tmp_path, monkeypatch):
    argv = inputs(tmp_path)
    monkeypatch.setattr(
        study,
        "_docker",
        lambda *a: "rootless" if a[0] == "info" else "sha256:" + "a" * 64,
    )

    def ready(cmd, log, timeout):
        log.write_text("1000:1000\n{}")
        return 0, 1

    monkeypatch.setattr(study, "_run", ready)
    monkeypatch.setattr(study, "run_one", lambda args, profile, *a: result(profile))
    monkeypatch.setattr(
        study,
        "compare",
        lambda *_: {"measurements": 3, "different": 0, "equal": True, "verdict": True},
    )
    assert study.main(argv + ["--candidate", "gpu", "--repeat", "2"]) == 0
    report = json.loads((tmp_path / "out/study.json").read_bytes())
    assert [p["order"] for p in report["pairs"]] == [["stock", "gpu"], ["gpu", "stock"]]
    assert report["summary"]["matched"] == 2
    assert not (tmp_path / "out/grader/tasks/splits").exists()
    assert (tmp_path / "out/study.md").exists()


def test_input_changes(tmp_path):
    inputs(tmp_path)
    sub = tmp_path / "sub"
    before = study._digest(sub)
    (sub / "test.py").write_text("new")
    assert study._digest(sub) != before
    (sub / "escape").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        study._digest(sub)


def test_resident_scope(tmp_path, monkeypatch):
    args = SimpleNamespace(
        uid="1001:1001",
        out=tmp_path,
        gpus="device=0",
        image_id="image",
        slots=2,
        threads=1,
        speculative_mc=True,
        timeout=3,
        repeat=2,
        resident=True,
    )
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    report = {"sessions": []}
    with (
        pytest.raises(RuntimeError, match="stop"),
        study.worker_session(args, tmp_path / "sub", 1, True, report),
    ):
        name = args.container
        study._run(
            ["voltroll.worker", "stock", "demo"], tmp_path / "out.log", 30, reuse=name
        )
        raise RuntimeError("stop")
    assert "--detach" in calls[0] and "--gpus" in calls[0]
    assert "--network=none" in calls[0] and "--cap-drop=ALL" in calls[0]
    assert calls[1][:5] == ["docker", "exec", name, "/opt/env/bin/python", "-m"]
    assert calls[2] == ["docker", "rm", "-f", name]
    assert args.container is None
    assert report["sessions"][0]["teardown_s"] >= 0


def test_stage_table_and_csv(tmp_path):
    r = result("stock")
    p = {"job": 1, "repeat": 1, "status": "single", "runs": [r]}
    report = {
        "image_id": "id",
        "profiles": ["stock"],
        "pairs": [p],
        "summary": study.totals([p], 1),
    }
    assert "| SPICE PVT and carry | 2.100 |" in study.markdown(report)
    study.stage_csv(report, tmp_path / "stages.csv")
    rows = (tmp_path / "stages.csv").read_text().splitlines()
    assert len(rows[1].split(",")) == len(rows[0].split(","))
    assert ",pvt,3," in rows[1]
