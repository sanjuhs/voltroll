import io
import json
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from voltroll.cli import Replay
from voltroll.timeline import main, markdown, phase, summarize, summarize_archive


def call(stage, start, wall, rc=0, **tags):
    return {"stage": stage, "start_s": start, "wall_s": wall, "rc": rc, **tags}


def receipt(root, rows, passed=True):
    records = [{"stage": "start", "engine": "ngspice"}, *rows]
    if passed is not None:
        records.append({"stage": "grade", "wall_s": 20, "passed": passed})
        (root / "result.json").write_text(json.dumps({"passed": passed}))
    (root / "timings.jsonl").write_text("\n".join(map(json.dumps, records)))
    return summarize(root)


def test_interval_union_and_wrapper_times(tmp_path):
    report = receipt(
        tmp_path,
        [
            call("python3", 0, 1),
            call("magic_ant", 2, 1),
            call("magic_drc", 1, 4),
            call("klayout", 4, 2),
            call("magic_lvs", 3, 1),
            call("netgen", 4, 1),
            call("magic_pex", 8, 1),
            call("ngspice", 9, 1, phase="svnm"),
            call("ngspice", 10, 3, phase="pvt"),
            call("ngspice", 11, 3, phase="mc"),
            call("ngspice", 10, 6, phase="pvt"),
            call("ngspice", 17, 1, phase="liberty"),
            call("yosys", 7, 1),
            call("openroad", 14, 5),
            {"stage": "queue", "start_s": 8, "wall_s": 2},
            call("simulation", 8, 11),
        ],
    )
    assert report["grade_wall_s"] == 20
    assert report["status"] == "passed"
    assert report["tool_active_s"] == 18
    assert report["bottleneck"] == "pvt"
    stages = report["stages"]
    assert stages["compile"]["active_s"] == 1
    assert stages["physical"]["active_s"] == 6
    assert stages["physical"]["span_s"] == 8
    assert stages["physical"]["calls"] == 6
    assert stages["spice"]["active_s"] == 8
    assert stages["spice"]["span_s"] == 9
    assert stages["pvt"]["min_s"] == 3
    assert stages["pvt"]["max_s"] == 6
    assert stages["simulation"]["active_s"] == 11
    assert "Monte Carlo" in markdown(report)


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        ("sim_ss", "pvt"),
        ("sim_ss_carry", "pvt"),
        ("sim_tt_c10", "pvt"),
        ("sim_ff/c2", "pvt"),
        ("mc_55/sim", "mc"),
        ("mc_4/sim/c2", "mc"),
        ("snm_sim", "svnm"),
        ("lib_chk_3", "liberty"),
        ("sim_tt/models/probe", "model_probe"),
        ("mc_0/secret", "spice_other"),
        ("sim_tt/secret", "spice_other"),
    ],
)
def test_phase(suffix, expected):
    assert phase(Path("private") / suffix) == expected


def test_timed_subprocess_errors_are_tagged_without_paths(tmp_path):
    runner = Replay.__new__(Replay)
    runner.stream = io.StringIO()
    runner.lock = threading.Lock()
    runner.start = time.monotonic()
    runner.run = Mock(
        side_effect=[
            subprocess.TimeoutExpired("private", 3),
            subprocess.CalledProcessError(8, "private"),
        ]
    )
    with pytest.raises(subprocess.TimeoutExpired):
        runner.timed_run(["ngspice", "private"], cwd="private/mc_3/sim")
    with pytest.raises(subprocess.CalledProcessError):
        runner.timed_run(["magic", "private"], cwd="private/drc")
    data = runner.stream.getvalue()
    assert "private" not in data
    report = receipt(tmp_path, list(map(json.loads, data.splitlines())), False)
    assert report["status"] == "timeout"
    assert report["stages"]["mc"]["timeouts"] == 1
    assert report["stages"]["spice"]["unknown_rc"] == 0
    assert report["stages"]["magic_drc"]["errors"] == 1


def test_error_vs_completed_negative_grade_and_cache(tmp_path):
    report = receipt(tmp_path, [call("magic_lvs", 1, 4)], False)
    assert report["status"] == "failed" and report["passed"] is False
    report = receipt(tmp_path, [call("simulation", 1, 2, rc=-4)], False)
    assert report["status"] == "error"
    report = receipt(tmp_path, [call("simulation", 0, 0.1, cache="hit")])
    assert report["cache_hits"] == 1 and "spice" not in report["stages"]


def test_native_and_archive(tmp_path, monkeypatch):
    path = tmp_path / "native.json"
    calls = [
        call("xyce", 1, 1, corner="ss"),
        call("xyce", 2, 3.002, None, phase="sensitive"),
    ]
    header = {"engine": "xyce", "parallel": True}
    body = {**header, "calls": calls, "grade_s": 5, "container_s": 6, "passed": False}
    path.write_text(json.dumps({"private": body}))
    report = summarize_archive(path, "private")
    assert report.pop("container_s") == 6
    assert report["status"] == "error"
    assert report["stages"]["pvt"]["calls"] == 1
    assert report["stages"]["spice_other"]["unknown_rc"] == 1
    assert report["stages"]["spice"]["timeouts"] == 0
    records = [header, *calls, {"stage": "grade", "wall_s": 5, "passed": False}]
    (tmp_path / "timings.jsonl").write_text("\n".join(map(json.dumps, records)))
    (tmp_path / "result.json").write_text('{"passed":false, "payload":"sensitive"}')
    assert summarize(tmp_path) == report
    md = tmp_path / "notes.md"
    out = tmp_path / "out.json"
    monkeypatch.setattr("voltroll.timeline.os.umask", lambda value: None)
    main([str(tmp_path), "-o", str(out), "--markdown", str(md)])
    assert json.loads(out.read_text()) == report
    assert "sensitive" not in out.read_text() + md.read_text()
    assert "Grade wall time 5.000 s" in md.read_text()


@pytest.mark.parametrize("wall", [-1, 21, "secret", True, float("nan"), float("inf")])
def test_reject_invalid_times(tmp_path, wall):
    with pytest.raises(ValueError):
        receipt(tmp_path, [call("magic_lvs", 0, wall)])


def test_interrupted_run_and_mismatched_grade(tmp_path):
    rows = [call("compile", 1, 1)]
    partial = receipt(tmp_path, rows, None)
    assert partial["passed"] is partial["grade_wall_s"] is None
    assert partial["status"] == "incomplete"
    assert "unavailable" in markdown(partial)
    receipt(tmp_path, rows)
    (tmp_path / "result.json").write_text('{"passed":false}')
    with pytest.raises(ValueError):
        summarize(tmp_path)
