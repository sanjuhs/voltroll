import hashlib
import json
import os

import pytest

from voltroll import archive, batch


def _receipt(index=1, passed=False, files=None):
    return {
        "submission_idx": index,
        "wall_s": 10.25,
        "result": {"passed": passed, "grade_wall_s": 9, "debug": "keep private"},
        "file_hashes": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in (files or {"layout.py": b"payload"}).items()
        },
    }


def _history(task, *records):
    task.mkdir(parents=True, exist_ok=True)
    (task / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def _summary(task, best, count):
    (task / "task_summary.json").write_text(
        json.dumps(
            {
                "task_id": task.name,
                "num_submissions": count,
                "elapsed_s": 300,
                "best_submission": best,
                "other": "keep private",
            }
        )
    )


def _launch(tmp_path, *args, out="private"):
    return archive.main([str(tmp_path / "run"), "--out", str(tmp_path / out), *args])


def _audit(tmp_path, out="private"):
    return json.loads((tmp_path / out / "audit.json").read_bytes())


def test_worker_best_per_task_relocatable_and_private(tmp_path, capsys):
    run = tmp_path / "run"
    best = _receipt(3, True)
    for name in ("b", "a"):
        task = run / name
        _history(task, _receipt(), best, _receipt(7, True))
        _summary(task, best, 3)
        final = task / "final_deliverables"
        final.mkdir()
        (final / "layout.py").write_bytes(b"payload")
        (final / "other.py").write_bytes(b"keep private")
        (task / "codex_run.jsonl").write_bytes(b"unreadable log")
    assert _launch(tmp_path) == 0
    out = tmp_path / "private"
    assert out.stat().st_mode & 0o077 == 0
    audit = _audit(tmp_path)
    assert audit["counts"]["recovered"] == 2
    assert "keep private" not in str(audit)
    assert "layout.py" not in capsys.readouterr().out
    moved = out.rename(tmp_path / "portable")
    jobs = batch.read_manifest(moved / "manifest.jsonl")
    assert jobs == [("a", moved / "000001"), ("b", moved / "000002")]
    for i, (_, directory) in enumerate(jobs):
        assert [p.name for p in directory.iterdir()] == ["layout.py"]
        task = audit["tasks"][i]
        assert task["elapsed_s"] == 300
        grade = task["attempts"][1]
        assert grade["job"] == i + 1
        assert grade["submission_idx"] == 3
        assert (grade["grade_wall_s"], grade["wall_s"]) == (9, 10.25)


def test_all_reports_holes_and_uses_full_snapshots(tmp_path, capsys):
    task = tmp_path / "run/chip"
    files = {"layout.py": b"code", "helpers/util.py": b"module"}
    _history(task, _receipt(), _receipt(3, files=files), _receipt(4, True))
    final = task / "final_deliverables"
    final.mkdir()
    (final / "layout.py").write_bytes(b"payload")
    assert _launch(tmp_path, "--attempt", "all") == 1
    assert "Incomplete" in capsys.readouterr().err
    report = _audit(tmp_path)["tasks"][0]["attempts"]
    assert report[0]["job"] == 1 and report[2]["job"] == 2
    assert report[1]["error"] == "hash_mismatch"
    assert "job" not in report[1]
    snapshot = tmp_path / "snapshots/chip/sub_3"
    (snapshot / "helpers").mkdir(parents=True)
    for name, data in files.items():
        (snapshot / name).write_bytes(data)
    args = [
        "--attempt",
        "3",
        "--task",
        "chip",
        "--snapshots",
        str(tmp_path / "snapshots"),
    ]
    assert _launch(tmp_path, *args, out="subset") == 0
    assert (tmp_path / "subset/000001/helpers/util.py").read_bytes() == b"module"
    with pytest.raises(SystemExit):
        _launch(tmp_path, *args, out="subset")


@pytest.mark.parametrize("state", ["absent", "changed", "hashless", "only_results"])
def test_unverified_is_never_replayed(tmp_path, state):
    task = tmp_path / "run/chip"
    record = _receipt()
    if state == "hashless":
        del record["file_hashes"]
    if state == "only_results":
        (task / "submission_results").mkdir(parents=True)
    else:
        _history(task, record)
    if state != "absent":
        final = task / "final_deliverables"
        final.mkdir()
        (final / "layout.py").write_bytes(b"changed")
    assert _launch(tmp_path, "--attempt", "last") == 1
    assert _audit(tmp_path)["counts"]["recovered"] == 0
    assert sorted(p.name for p in (tmp_path / "private").iterdir()) == ["audit.json"]


def test_summary_fallback_does_not_imply_complete_history(tmp_path):
    task = tmp_path / "run/chip"
    (task / "sub_2").mkdir(parents=True)
    (task / "sub_2/layout.py").write_bytes(b"payload")
    _summary(task, _receipt(2, True), 3)
    assert _launch(tmp_path) == 0
    assert _launch(tmp_path, "--attempt", "all", out="some") == 1
    assert _audit(tmp_path, "some")["counts"]["warnings"] == 1
    assert _launch(tmp_path, "--attempt", "last", out="last") == 1
    assert _audit(tmp_path, "last")["counts"]["recovered"] == 0


@pytest.mark.parametrize(
    "name",
    [
        "../file.py",
        "/file.py",
        "a/./b.py",
        "a//b.py",
        "a/.git/file.py",
        "a/file.v",
        "bad\\file.py",
        "nul\0.py",
        "setup.so",
        "x/../b.py",
    ],
)
def test_path_validation(tmp_path, name):
    _history(tmp_path / "run/chip", _receipt(files={name: b"text"}))
    with pytest.raises(SystemExit):
        _launch(tmp_path)
    assert not (tmp_path / "private").exists()


@pytest.mark.parametrize(
    "kind", ["metadata", "symlink", "directory", "hardlink", "fifo"]
)
def test_link_and_special_files_fail_closed(tmp_path, kind):
    task = tmp_path / "run/chip"
    _history(task, _receipt())
    source = tmp_path / "outside"
    source.write_bytes(b"payload")
    sub = task / "sub_1"
    target = sub / "layout.py"
    if kind == "directory":
        sub.symlink_to(tmp_path)
        source.rename(tmp_path / "layout.py")
    else:
        sub.mkdir()
        if kind == "metadata":
            history = task / "history.jsonl"
            history.rename(source)
            history.symlink_to(source)
        elif kind == "symlink":
            target.symlink_to(source)
        elif kind == "hardlink":
            target.hardlink_to(source)
        else:
            os.mkfifo(target)
    with pytest.raises(SystemExit):
        _launch(tmp_path)
    assert not (tmp_path / "private/manifest.jsonl").exists()


@pytest.mark.parametrize(
    "kind", ["count", "index", "best", "task", "time", "duplicate"]
)
def test_reject_ambiguous_evidence(tmp_path, kind):
    task = tmp_path / "run/chip"
    record = _receipt()
    if kind == "time":
        record["wall_s"] = -1
    if kind == "task":
        record["result"]["task_id"] = "other"
    _history(task, record)
    if kind == "count":
        _summary(task, record, 3)
    elif kind == "index":
        _history(task, record, record)
    elif kind == "best":
        _summary(task, _receipt(1, True), 1)
    elif kind == "duplicate":
        (task / "history.jsonl").write_text('{"result": {}, "result": {}}')
    with pytest.raises(SystemExit):
        _launch(tmp_path)
    assert not (tmp_path / "private").exists()


def test_inconsistent_official_verdict(tmp_path):
    task = tmp_path / "run/chip"
    best = _receipt(1, True)
    _history(task, best)
    _summary(task, best, 1)
    path = task / "task_summary.json"
    data = json.loads(path.read_bytes())
    data["official_pass"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        _launch(tmp_path)
