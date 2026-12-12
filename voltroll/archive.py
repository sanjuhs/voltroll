"""Recover byte-verified submissions from private, synced V3 worker bundles.

Point this at a run directory containing one subdirectory per task. Only the
paths recorded in file_hashes are copied. Session logs are never evaluated.
A hash match checks the supplied receipt. It cannot establish authorship.
Keep the output private. Review code before running a separate replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .batch import _decode
from .cache import write_json

_EXTENSIONS = {".py", ".gds", ".oas", ".sp", ".spice", ".lef", ".lib", ".v"}
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def _file(root, parts):
    """Open a regular file without following links in any untrusted component."""
    directory = os.open(root, _DIRECTORY)
    try:
        for name in parts[:-1]:
            parent = directory
            directory = os.open(name, _DIRECTORY, dir_fd=parent)
            os.close(parent)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(parts[-1], flags, dir_fd=directory), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Expected a regular archive file without hard links")
            yield stream
    finally:
        os.close(directory)


def _metadata(root, task, name):
    try:
        with _file(root, (task, name)) as stream:
            data = stream.read(64 * 1024**2 + 1)
            if len(data) > 64 * 1024**2:
                raise ValueError("Archive metadata exceeds 64 MiB")
            return data
    except FileNotFoundError:
        return None


def _parts(name):
    parts = name.split("/")
    if (
        len(parts) > 64
        or any(p in ("", ".", "..") for p in parts)
        or any(ord(c) < 32 or c in "\\:" for c in name)
        or Path(name).suffix.lower() not in _EXTENSIONS
        or (
            len(parts) > 1
            and (
                not name.endswith(".py")
                or any(p.startswith(".") or p == "__pycache__" for p in parts)
            )
        )
    ):
        raise ValueError("Unsafe or unsupported submission path")
    return parts


def _seconds(n):
    if n is None or (type(n) in (int, float) and math.isfinite(n) and n >= 0):
        return n
    raise ValueError("Invalid wall time")


def _entry(task, item):
    if not isinstance(item, dict) or not item:
        raise ValueError("Expected a submission record")
    number = item.get("submission_idx")
    result = item.get("result")
    if (
        type(number) is not int
        or number < 1
        or not isinstance(result, dict)
        or result.get("task_id", task) != task
        or type(result.get("passed")) is not bool
    ):
        raise ValueError("Invalid submission index, task or verdict")
    hashes = item.get("file_hashes")
    if hashes is not None:
        if not isinstance(hashes, dict):
            raise ValueError("Invalid file_hashes")
        for name, digest in hashes.items():
            _parts(name)
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("Invalid SHA-256")
    return {
        "submission_idx": number,
        "passed": result["passed"],
        "wall_s": _seconds(item.get("wall_s")),  # Includes container startup.
        "grade_wall_s": _seconds(result.get("grade_wall_s")),
        "file_hashes": hashes,
    }


def _select(root, task, attempt):
    raw = _metadata(root, task, "task_summary.json")
    summary = _decode(raw) if raw is not None else {}
    if not isinstance(summary, dict) or summary.get("task_id", task) != task:
        raise ValueError("Task summary does not match its directory")
    history = _metadata(root, task, "history.jsonl") or b""
    records = [
        _entry(task, _decode(line)) for line in history.splitlines() if line.strip()
    ]
    if len({r["submission_idx"] for r in records}) != len(records):
        raise ValueError("Duplicate submission index")
    best = summary.get("best_submission")
    if best is not None:
        best = _entry(task, best)
    count = summary.get("num_submissions")
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("Invalid submission count")

    # The worker picks the first pass, otherwise the last completed grade.
    if records:
        expected = next((r for r in records if r["passed"]), records[-1])
        if best is not None and best != expected:
            raise ValueError("Summary and history disagree on the best submission")
        if count is not None and count != len(records):
            raise ValueError("Incomplete submission history")
        best = expected
    elif best:
        if count == 0:
            raise ValueError("Inconsistent submission count")
        records = [best]

    if (
        best
        and "official_pass" in summary
        and summary["official_pass"] is not best["passed"]
    ):
        raise ValueError("Summary and best verdict disagree")
    complete = bool(history.strip()) or count == 1
    warning = None
    if attempt == "best":
        selected = [best] if best else []
    elif attempt == "last":
        selected = records[-1:] if complete else []
    elif attempt == "all":
        selected = records
        if not complete:
            warning = "incomplete_history"
    else:
        selected = [r for r in records if r["submission_idx"] == int(attempt)]
    if not selected:
        warning = "missing_attempt_or_history"
    for entry in records:
        entry["selected"] = entry in selected
    return {
        "task_id": task,
        "elapsed_s": _seconds(summary.get("elapsed_s")),  # Entire agent session.
        "num_submissions": count,
        "attempts": records,
        "warning": warning,
    }


def _copy(root, prefix, hashes, dest):
    for name, digest in hashes.items():
        parts = _parts(name)
        path = dest.joinpath(*parts)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _file(root, (*prefix, *parts)) as source, path.open("xb") as target:
            checksum = hashlib.sha256()
            while block := source.read(1024 * 1024):
                checksum.update(block)
                target.write(block)
            if checksum.hexdigest() != digest:
                return False
    return True


def _recover(root, snapshots, task, entry, dest):
    hashes = entry["file_hashes"]
    if not hashes:
        entry["error"] = "missing_file_hashes"
        return False
    sub = f"sub_{entry['submission_idx']}"
    candidates = [(root, sub), (root, "final_deliverables")]
    if snapshots:
        candidates.insert(0, (snapshots, sub))
    entry["error"] = "missing_files"
    for base, directory in candidates:
        with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
            try:
                if not _copy(base, (task, directory), hashes, Path(staging)):
                    entry["error"] = "hash_mismatch"
                    continue
            except FileNotFoundError:
                continue
            Path(staging).rename(dest)
            del entry["error"]
            entry["source"] = directory
            return True
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New private directory")
    parser.add_argument(
        "--task", action="append", help="Restrict to a task (repeatable)"
    )
    parser.add_argument(
        "--attempt", default="best", help="best (default), last, all or N"
    )
    parser.add_argument(
        "--snapshots", type=Path, help="Additional root containing TASK/sub_N"
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"best|last|all|[1-9][0-9]*", args.attempt):
        parser.error("Select best, last, all or a positive attempt number")
    try:
        tasks = sorted(
            set(
                args.task
                or [
                    p.name
                    for p in args.run.iterdir()
                    if p.is_dir() and not p.name.startswith(".")
                ]
            )
        )
        if not tasks or any(
            not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", t) for t in tasks
        ):
            raise ValueError("Expected task directories under the run directory")
        reports = [_select(args.run, t, args.attempt) for t in tasks]
        args.out.mkdir(mode=0o700, parents=True)
        rows = []
        missing = 0
        for report in reports:
            task = report["task_id"]
            for entry in report["attempts"]:
                if not entry["selected"]:
                    continue
                job = len(rows) + 1
                name = f"{job:06d}"
                if _recover(args.run, args.snapshots, task, entry, args.out / name):
                    rows.append({"task_id": task, "submission_dir": name})
                    entry["job"] = job
                else:
                    missing += 1
        counts = {
            "tasks": len(tasks),
            "recovered": len(rows),
            "unverified": missing,
            "warnings": sum(bool(r["warning"]) for r in reports),
        }
        write_json(args.out / "audit.json", {"counts": counts, "tasks": reports})
        if rows:
            with (args.out / "manifest.jsonl").open("x", encoding="utf-8") as output:
                for row in rows:
                    print(json.dumps(row), file=output)
        print(json.dumps(counts))
        if missing or counts["warnings"]:
            print(
                "Incomplete recovery. Check audit.json. Results and traces alone "
                "cannot verify the original files. Only verified jobs are included.",
                file=sys.stderr,
            )
            return 1
        return 0
    except FileExistsError:
        parser.error(
            "Choose a new output directory and ensure all input paths are distinct"
        )
    except OSError as exc:
        parser.error(f"Failed to open private files safely ({exc.strerror})")
    except (ValueError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
