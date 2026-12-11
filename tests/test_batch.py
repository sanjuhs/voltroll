import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from voltroll import batch


def _setup(folder, tasks):
    (folder / "trusted archive").mkdir()
    manifest = folder / "input.jsonl"
    manifest.write_text(
        "".join(
            json.dumps({"task_id": key, "submission_dir": "trusted archive"}) + "\n"
            for key in tasks
        )
    )
    out = folder / "private run"
    return [str(manifest), "--out", str(out), "--jobs", "2", "--slots", "4"], out


def test_batch_multiple_processes(tmp_path, monkeypatch):
    # A tiny worker shim exercises the exact subprocess invocation without EDA.
    monkeypatch.chdir(tmp_path)
    pkg = tmp_path / "voltroll"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    (pkg / "__main__.py").write_text("""
from pathlib import Path
import json, sys
args = sys.argv
assert args[1] == 'grade'
def get(key):
    return args[args.index(key) + 1]
work = Path(get('--work-dir'))
task = get('--task-id')
work.mkdir()
(work / 'timings.jsonl').touch()
(work / 'args.json').write_text(json.dumps(args))
if task == 'bad':
    (work / 'result.json').write_text('{"passed":1}')
elif task == 'ambiguous':
    (work / 'result.json').write_text('{"passed":false,"passed":true}')
elif task == 'corrupt':
    (work / 'result.json').write_text('{')
elif task != 'missing':
    (work / 'result.json').write_text(json.dumps(dict(passed=task != 'fail')))
print('worker stdout')
sys.exit(7 if task == 'exit' else 0)
""")
    tasks = ["ok", "fail", "missing", "bad", "corrupt", "exit", "ambiguous"]
    options, out = _setup(tmp_path, tasks)
    assert batch.main(options) == 1
    rows = {
        r["job"]: r
        for r in map(json.loads, (out / "jobs.jsonl").read_text().splitlines())
    }
    assert [rows[i]["error"] for i in range(1, 8)] == [
        None,
        None,
        "missing_result",
        "invalid_result",
        "invalid_result",
        "worker_exit",
        "invalid_result",
    ]
    assert rows[6]["returncode"] == 7
    assert rows[6]["passed"] is None
    summary = json.loads((out / "summary.json").read_text())
    assert summary["completed"] == 2
    assert summary["passed"] == summary["failed"] == 1
    assert summary["errors"] == 5
    for i, task in enumerate(tasks, 1):
        directory = out / f"{i:06d}"
        assert (directory / "worker.log").read_text().strip() == "worker stdout"
        args = json.loads((directory / "grade" / "args.json").read_text())
        assert args[args.index("--task-id") + 1] == task
        assert args[args.index("--submission-dir") + 1] == str(
            tmp_path / "trusted archive"
        )
        assert args[args.index("--slot-dir") + 1] == str(out / "slots")
        assert args[args.index("--slots") + 1] == "4"


@pytest.mark.parametrize("use_plugin", [False, True])
@pytest.mark.parametrize("engine", ["ngspice", "xyce"])
def test_parallel_flags_and_valid_failure(tmp_path, monkeypatch, use_plugin, engine):
    args, out = _setup(tmp_path, ["repeat"] * 4)
    args.extend(["--engine", engine])
    plugin = tmp_path / "plugin.so"
    plugin.touch()
    if use_plugin:
        extra = ["--plugin", str(plugin), "--speculative-mc"]
    else:
        extra = [
            "--cache",
            str(tmp_path / "cache"),
            "--runtime-id",
            "a" * 64,
            "--speculative-mc",
        ]
    barrier = threading.Barrier(2, timeout=5)

    def fake_run(cmd, **kwargs):
        assert cmd[0:4] == [sys.executable, "-m", "voltroll", "grade"]
        assert cmd[cmd.index("--engine") + 1] == engine
        assert cmd[-len(extra) :] == extra
        barrier.wait()
        grade = Path(cmd[cmd.index("--work-dir") + 1])
        grade.mkdir()
        (grade / "result.json").write_text('{"passed":false}')
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(batch.subprocess, "run", fake_run)
    assert batch.main(args + extra) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["failed"] == summary["completed"] == 4
    assert summary["errors"] == 0
    with pytest.raises(SystemExit):
        batch.main(args + extra)  # stale output rejected


def test_percentiles():
    rows = [{"passed": False, "elapsed_s": i} for i in range(1, 21)]
    rows.append({"passed": None, "elapsed_s": 1000})
    summary = batch.summarize(rows, 3600)
    assert (summary["p50_s"], summary["p95_s"], summary["grades_per_hour"]) == (
        10,
        19,
        20,
    )
    errors = batch.summarize(rows[-1:], 2)
    assert errors["p50_s"] is errors["p95_s"] is None
    assert errors["grades_per_hour"] == 0


def test_validate_before_dispatch(tmp_path):
    args, out = _setup(tmp_path, ["ok"])
    for flags in [
        ["--jobs", "0"],
        ["--slots", "-1"],
        ["--cache", "unbound"],
        ["--plugin", "missing"],
    ]:
        with pytest.raises(SystemExit):
            batch.main(args + flags)
    with Path(args[0]).open("a") as dest:
        dest.write("{}\n")
    with pytest.raises(SystemExit):
        batch.main(args)
    assert not out.exists()
