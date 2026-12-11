"""Replay trusted archived submissions on a single private worker."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .cache import write_json


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _invalid_constant(token):
    raise ValueError(f"Invalid JSON constant {token}")


def _decode(raw):
    return json.loads(
        raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
    )


def read_manifest(path):
    jobs = []
    with path.open(encoding="utf-8") as src:
        for number, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                obj = _decode(line)
                if not isinstance(obj, dict) or set(obj) != {
                    "task_id",
                    "submission_dir",
                }:
                    raise ValueError("Expected exactly task_id and submission_dir")
                if not all(
                    isinstance(v, str) and v.strip() and "\0" not in v
                    for v in obj.values()
                ):
                    raise ValueError("Expected nonempty strings")
                directory = (path.parent / obj["submission_dir"]).resolve()
                if not directory.is_dir():
                    raise ValueError("Submission directory does not exist")
            except (OSError, ValueError, RecursionError) as exc:
                raise ValueError(f"Manifest line {number}: {exc}") from exc
            jobs.append((obj["task_id"], directory))
    if not jobs:
        raise ValueError("No jobs in manifest")
    return jobs


def _worker(number, job, out, options):
    task, submission = job
    directory = out / f"{number:06d}"
    grade = directory / "grade"
    cmd = [
        sys.executable,
        "-m",
        "voltroll",
        "grade",
        "--task-id",
        task,
        "--submission-dir",
        str(submission),
        "--work-dir",
        str(grade),
        *options,
    ]
    start = time.monotonic()
    row = {"job": number, "returncode": None, "passed": None, "error": None}
    try:
        directory.mkdir(mode=0o700)
        with (directory / "worker.log").open("xb") as log:
            process = subprocess.run(
                cmd,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        row["returncode"] = process.returncode
        if process.returncode:
            row["error"] = "worker_exit"
        else:
            try:
                result = _decode((grade / "result.json").read_bytes())
                if (
                    not isinstance(result, dict)
                    or type(result.get("passed")) is not bool
                ):
                    raise ValueError("Missing Boolean verdict")
                row["passed"] = result["passed"]
            except FileNotFoundError:
                row["error"] = "missing_result"
            except (ValueError, RecursionError):
                row["error"] = "invalid_result"
    except OSError:
        row["error"] = "worker_io"
    row["elapsed_s"] = time.monotonic() - start
    return row


def summarize(rows, wall):
    latencies = sorted(r["elapsed_s"] for r in rows if r["passed"] is not None)
    done = len(latencies)
    passed = sum(r["passed"] is True for r in rows)

    def percentile(fraction):
        return latencies[math.ceil(fraction * done) - 1] if done else None

    return {
        "jobs": len(rows),
        "completed": done,
        "passed": passed,
        "failed": done - passed,
        "errors": len(rows) - done,
        "elapsed_s": wall,
        "grades_per_hour": 3600 * done / wall if wall else None,
        "p50_s": percentile(0.50),
        "p95_s": percentile(0.95),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, required=True, help="Concurrent grades")
    parser.add_argument(
        "--slots", type=int, required=True, help="Shared simulator slots"
    )
    parser.add_argument("--engine", choices=("ngspice", "xyce"), default="ngspice")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--runtime-id")
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--speculative-mc", action="store_true")
    parser.add_argument("--model-bins", action="store_true")
    parser.add_argument("--klu-pivot", action="store_true")
    args = parser.parse_args(argv)
    if min(args.jobs, args.slots) <= 0:
        parser.error("--jobs and --slots must be positive")
    out = args.out.resolve()
    slot_dir = out / "slots"
    options = [
        "--slot-dir",
        str(slot_dir),
        "--slots",
        str(args.slots),
        "--engine",
        args.engine,
    ]
    if args.cache is not None or args.runtime_id is not None:
        if not args.cache or not re.fullmatch("[a-f0-9]{64}", args.runtime_id or ""):
            parser.error("--cache requires --runtime-id and a lowercase SHA-256 digest")
        options += [
            "--cache",
            str(args.cache.resolve()),
            "--runtime-id",
            args.runtime_id,
        ]
    if args.plugin:
        if args.cache:
            parser.error("--plugin requires fresh measurements without --cache")
        if not args.plugin.is_absolute() or not args.plugin.is_file():
            parser.error("--plugin requires an existing absolute file path")
        options += ["--plugin", str(args.plugin)]
    if args.model_bins:
        if args.cache or args.engine != "ngspice":
            parser.error("model bins require a fresh ngspice replay")
        options.append("--model-bins")
    if args.klu_pivot:
        if args.cache or args.engine != "ngspice":
            parser.error("KLU pivot experiments require a fresh ngspice replay")
        options.append("--klu-pivot")
    if args.speculative_mc:
        options.append("--speculative-mc")
    try:
        jobs = read_manifest(args.manifest)
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(out.iterdir()):
            parser.error("--out must be a new or empty private directory")
        slot_dir.mkdir(mode=0o700)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    rows = []
    with (out / "jobs.jsonl").open("x", encoding="utf-8") as log:
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [
                pool.submit(_worker, i, job, out, options)
                for i, job in enumerate(jobs, 1)
            ]
            try:
                for future in as_completed(futures):
                    row = future.result()
                    print(json.dumps(row), file=log, flush=True)
                    rows.append(row)
            finally:
                for future in futures:
                    future.cancel()  # Stop pending work on interruption or a log error.
        summary = summarize(rows, time.monotonic() - start)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary))
    return int(summary["errors"] > 0)


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
