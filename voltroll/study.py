"""Time reviewed V3 submissions with fresh or resident Docker workers."""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import timeline
from .batch import read_manifest
from .cache import write_json
from .cli import positive
from .compare import compare
from .worker import PROFILES

# Restrict mounts to code required by the grader. No git history, sessions,
# split files, saved results, reference designs or sibling submissions.
_GRADER = (
    "grader/*.py",
    "env/__init__.py",
    "env/schemas.py",
    "tasks/__init__.py",
    "tasks/true_v3_slice.py",
    "tasks/build_true_v3_suite.py",
)
_BAD = (
    OSError,
    ValueError,
    TypeError,
    IndexError,
    KeyError,
    OverflowError,
    AttributeError,
)


def _snapshot(repo, target):
    target.mkdir(mode=0o700)
    for pattern in _GRADER:
        for src in repo.glob(pattern):
            if src.is_symlink() or not src.resolve().is_relative_to(repo):
                raise ValueError("Unexpected link in grader")
            dst = target / src.relative_to(repo)
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
    for name in ("grader/true_v3.py", "tasks/true_v3_slice.py", "env/schemas.py"):
        if not (target / name).is_file():
            raise ValueError("Incomplete V3 grader checkout")


def _digest(root):
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Special file in input tree")
        if path.is_file():
            name = path.relative_to(root).as_posix().encode()
            h.update(len(name).to_bytes(8, "big") + name)
            with path.open("rb") as f:
                value = hashlib.sha256()
                while block := f.read(1 << 20):
                    value.update(block)
                h.update(value.digest())
    return h.hexdigest()


def _bind(path, dest, readonly=True):
    if any(c in str(path) for c in ',\n"'):
        raise ValueError("Mount paths cannot contain commas, newlines or double quotes")
    spec = f"type=bind,src={path},dst={dest}"
    return ["--mount", spec + (",readonly" if readonly else "")]


def _run(cmd, log, timeout, *, reuse=None, detach=None):
    name = reuse or detach or "vr-" + uuid.uuid4().hex
    with log.open("xb") as stream:
        start = time.monotonic()
        try:
            proc = subprocess.run(
                ["docker", "exec", reuse, "/opt/env/bin/python", "-m", *cmd]
                if reuse
                else [
                    "docker",
                    "run",
                    "--name",
                    name,
                    "--rm",
                    *(["--detach"] if detach else []),
                    "--pull=never",
                    "--read-only",
                    "--network=none",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--pids-limit=2048",
                    "--tmpfs",
                    "/tmp:rw,nosuid,nodev,size=4g",
                    *cmd,
                ],
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            # Terminating just the Docker client can leave a running solver.
            subprocess.run(
                ["docker", "rm", "-f", name],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=60,
            )
            if isinstance(exc, KeyboardInterrupt):
                raise
            return None, time.monotonic() - start
    return proc.returncode, time.monotonic() - start


def mounts(args, sub, writable, gpu):
    cmd = ["--user", args.uid]
    if gpu:
        cmd.extend(["--gpus", args.gpus])
    return (
        cmd
        + _bind(args.out / "grader", "/opt/grader")
        + _bind(sub, "/sub")
        + _bind(writable, writable, readonly=False)
    )


@contextmanager
def worker_session(args, sub, job, gpu, report):
    args.container = None
    if not args.resident:
        yield
        return
    name = "vr-" + uuid.uuid4().hex
    root = args.out / f"{job:06d}"
    root.mkdir()
    cmd = mounts(args, sub, root, gpu)
    # A finite maximum lifetime also stops an orphan if the host disappears.
    cmd += [
        "--entrypoint",
        "/usr/bin/sleep",
        args.image_id,
        str(args.timeout * args.repeat * 2 + 600),
    ]
    rc, elapsed = _run(cmd, root / "startup.log", 300, detach=name)
    if rc != 0:
        raise RuntimeError("Resident worker startup failed")
    args.container = name
    stats = {"job": job, "startup_s": elapsed}
    report["sessions"].append(stats)
    try:
        yield
    finally:
        then = time.monotonic()
        proc = subprocess.run(
            ["docker", "rm", "-f", name], capture_output=True, timeout=90, check=False
        )
        stats["teardown_s"] = time.monotonic() - then
        if proc.returncode != 0 and b"No such container" not in proc.stderr:
            raise RuntimeError(f"Could not confirm teardown of {name}")
        args.container = None


def run_one(args, profile, task, sub, directory):
    directory.mkdir()
    grade = directory / "data" / "grade"
    grade.parent.mkdir()
    # Bind at the same path so the host can resolve absolute PEX includes.
    reuse = getattr(args, "container", None)
    cmd = (
        []
        if reuse
        else [*mounts(args, sub, grade.parent, profile == "gpu"), args.image_id]
    )
    cmd += [
        "voltroll.worker",
        profile,
        task,
        "--slots",
        str(args.slots),
        "--threads",
        str(args.threads),
        "--work-dir",
        str(grade),
    ]
    if args.speculative_mc:
        cmd.append("--speculative-mc")
    rc, wall = _run(cmd, directory / "worker.log", args.timeout, reuse=reuse)
    record = {
        "profile": profile,
        "resident": bool(reuse),
        "container_s": wall,
        "returncode": rc,
        "passed": None,
        "grade_wall_s": None,
        "status": "incomplete",
        "stages": {},
    }
    try:
        report = timeline.summarize(grade)
        record.update(report)
        if report["passed"] is not None:
            cfg = json.loads((grade / "result.json").read_bytes())["voltroll"]
            for field in (
                "accepted",
                "fallback",
                "rejected",
                "model_bins_selected",
                "model_bins_bypassed",
                "threads",
                "slots",
                "chunk_size",
                "speculative_mc",
                "plugin_sha256",
            ):
                record[field] = cfg[field]
            if profile == "gpu" and not (cfg["plugin_sha256"] and cfg["accepted"] > 0):
                record["status"] = "unused_gpu"
        if rc is None:
            record["status"] = "container_timeout"
        elif rc:
            record["status"] = "container_error"
        (directory / "timing.md").write_text(timeline.markdown(record))
    except _BAD:
        record["status"] = "container_timeout" if rc is None else "invalid_receipt"
    write_json(directory / "timing.json", record)
    return record


def pair(directory, runs):
    """Only report a ratio when both clean grades did equivalent work."""
    if len(runs) != 2:
        return {"status": "single"}
    left, right = runs
    if any(
        r["status"] != "passed"
        or r["returncode"] != 0
        or r.get("cache_hits")
        or r.get("passed") is not True
        for r in runs
    ):
        return {"status": "not_two_passes"}
    if right["profile"] == "gpu" and not right.get("accepted"):
        return {"status": "unused_gpu"}
    if right["profile"] == "bins" and not right.get("model_bins_selected"):
        return {"status": "unused_bins"}
    for key in ("threads", "slots", "chunk_size", "speculative_mc"):
        if left[key] != right[key]:
            return {"status": "different_schedule"}
    for key in (
        "compile",
        "magic_drc",
        "klayout",
        "magic_ant",
        "magic_lvs",
        "netgen",
        "magic_pex",
        "svnm",
        "pvt",
        "mc",
        "liberty",
        "spice_other",
        "yosys",
        "openroad",
    ):
        if len({r["stages"].get(key, {}).get("calls", 0) for r in runs}) != 1:
            return {"status": "different_coverage"}
    try:
        match = compare(*(directory / r["profile"] / "data" / "grade" for r in runs))
    except _BAD:
        return {"status": "incomparable_receipts"}
    result = {"measurements": match["measurements"], "different": match["different"]}
    if not match["verdict"] or not match["equal"] or not match["measurements"]:
        return dict(result, status="measurement_mismatch")
    return dict(
        result,
        status="matched",
        container_ratio=left["container_s"] / right["container_s"],
        grade_ratio=left["grade_wall_s"] / right["grade_wall_s"],
    )


def totals(pairs, requested):
    result = {
        "requested": requested,
        "finished": len(pairs),
        "matched": sum(p["status"] == "matched" for p in pairs),
    }
    if result["matched"] == requested and requested:
        for key in ("container_s", "grade_wall_s"):
            a, b = [sum(p["runs"][i][key] for p in pairs) for i in (0, 1)]
            result[key] = {
                "baseline": a,
                "candidate": b,
                "ratio": a / b,
                "median_paired_ratio": statistics.median(
                    p["runs"][0][key] / p["runs"][1][key] for p in pairs
                ),
            }
    return result


def stage_csv(report, path):
    """Long-form seconds, one line per stage, suitable for spreadsheet pivots."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "job",
                "repeat",
                "profile",
                "status",
                "comparison",
                "container_s",
                "grade_s",
                "stage",
                "calls",
                "min_s",
                "max_s",
                "active_s",
                "span_s",
                "errors",
                "timeouts",
                "unknown_rc",
            ]
        )
        for trial in report["pairs"]:
            for run in trial["runs"]:
                prefix = [
                    trial["job"],
                    trial["repeat"],
                    run["profile"],
                    run["status"],
                    trial["status"],
                    run["container_s"],
                    run["grade_wall_s"],
                ]
                if not run["stages"]:
                    writer.writerow([*prefix, "unavailable", *([None] * 8)])
                for key, stage in run["stages"].items():
                    writer.writerow(
                        [
                            *prefix,
                            key,
                            *(
                                stage.get(k)
                                for k in (
                                    "calls",
                                    "min_s",
                                    "max_s",
                                    "active_s",
                                    "span_s",
                                    "errors",
                                    "timeouts",
                                    "unknown_rc",
                                )
                            ),
                        ]
                    )


def markdown(report):
    lines = [
        "# Docker replay timings",
        "",
        f"Image `{report['image_id']}`",
        "",
        (
            (
                "Docker times measure exec in a resident container per job. "
                if report.get("resident")
                else "Each run starts a fresh container. "
            )
            + "Wall times in seconds. Physical and SPICE "
            "columns count simultaneous calls once within each group. A dash means unavailable."
        ),
        "",
        "| Job | Repeat | Worker | Status | Docker | Grade | Physical | SPICE | GPU solves | Ratio |",
        "|---:|---:|:---|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in report["pairs"]:
        for i, r in enumerate(p["runs"]):
            name = r["profile"]
            duration = lambda t: f"{t:.3f}" if t is not None else "–"
            times = [r["container_s"], r["grade_wall_s"]]
            times += [
                r["stages"].get(k, {}).get("active_s") for k in ("physical", "spice")
            ]
            ratio = (
                f"{p['container_ratio']:.3f}×" if i and "container_ratio" in p else "–"
            )
            if i and p["status"] != "matched":
                ratio = p["status"]
            ref = f"{p['job']:06d}/{p['repeat']:03d}/{name}"
            link = f"[{name}]({ref}/timing.json)"
            lines.append(
                f"| {p['job']} | {p['repeat']} | {link} | {r['status']} | "
                + " | ".join(map(duration, times))
                + f" | {r.get('accepted', '–')} | {ratio} |"
            )
    if report.get("resident"):
        overhead = sum(
            item["startup_s"] + item.get("teardown_s", 0) for item in report["sessions"]
        )
        lines.extend(
            [
                "",
                f"Resident setup and teardown took {overhead:.3f} s outside the per-run times.",
            ]
        )
    if "study_s" in report:
        lines.extend(
            [
                "",
                f"Full experiment including preflight and comparisons took {report['study_s']:.3f} s.",
            ]
        )
    t = report["summary"]
    lines.extend(
        [
            "",
            (
                f"{t['finished']}/{t['requested']} trials finished. "
                f"{t['matched']} pairs passed with identical recorded measurements."
            ),
        ]
    )
    if "container_s" in t:
        s = t["container_s"]
        lines.extend(
            [
                "",
                (
                    f"Total container time was {s['baseline']:.3f} s for the baseline and "
                    f"{s['candidate']:.3f} s for the candidate. The ratio was **{s['ratio']:.3f}×**."
                ),
            ]
        )
    lines.extend(
        [
            "",
            (
                "Ratios divide baseline wall time by candidate wall time. Values below 1 "
                "mean slower. Preflight, archive import and offline comparison are excluded. "
                "GPU counts are accepted linear solves. See each worker directory for timing.md."
            ),
        ]
    )
    lines.extend(
        [
            "",
            "## Median active seconds per stage",
            "",
            (
                "Each block covers up to five jobs. Cells include every available observation "
                "even on a failed grade. Check coverage and verdicts above before comparing times."
            ),
            "",
        ]
    )
    profiles = report.get(
        "profiles", [r["profile"] for r in report["pairs"][0]["runs"]]
    )
    jobs = sorted({p["job"] for p in report["pairs"]})
    for i in range(0, len(jobs), 5):
        cols = [(n, mode) for n in jobs[i : i + 5] for mode in profiles]
        lines += [
            "| Stage | " + " | ".join(f"{n} {m}" for n, m in cols) + " |",
            "|:---|" + "---:|" * len(cols),
        ]
        for key, label in timeline._LABELS.items():
            cells = []
            for n, mode in cols:
                values = [
                    r["stages"][key]["active_s"]
                    for p in report["pairs"]
                    if p["job"] == n
                    for r in p["runs"]
                    if r["profile"] == mode and key in r["stages"]
                ]
                cells.append(f"{statistics.median(values):.3f}" if values else "–")
            if any(v != "–" for v in cells):
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def _docker(*opts):
    return subprocess.check_output(["docker", *opts], text=True, timeout=30).strip()


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument(
        "--grader", type=Path, required=True, help="Private V3 repository root"
    )
    p.add_argument("--out", type=Path, required=True, help="New private directory")
    p.add_argument("--image", default="voltroll:sky130")
    p.add_argument("--slots", type=positive, required=True)
    p.add_argument(
        "--resident",
        action="store_true",
        help="Reuse a container across profiles and repeats of one trusted submission",
    )
    p.add_argument("--repeat", type=positive, default=1)
    p.add_argument(
        "--timeout", type=positive, default=1800, help="Seconds per container"
    )
    p.add_argument("--threads", type=positive, default=1)
    p.add_argument("--speculative-mc", action="store_true")
    p.add_argument("--gpus", default="all", help="Docker device selector")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--candidate", choices=("indexed", "bins", "gpu"))
    mode.add_argument("--only", choices=PROFILES, help="Single profile without ratios")
    p.add_argument("--baseline", choices=("stock", "indexed"), default="stock")
    args = p.parse_args(argv)
    started = time.monotonic()
    profiles = [args.only] if args.only else [args.baseline, args.candidate]
    if len(set(profiles)) < len(profiles):
        p.error("choose distinct profiles")
    if args.only in ("toronto", "xyce") and (args.threads != 1 or args.speculative_mc):
        p.error("use the built-in thread and scheduling settings for this profile")
    if args.threads > 96 or args.image.startswith("-"):
        p.error("invalid image or thread count")
    try:
        jobs = read_manifest(args.manifest)
        args.out = args.out.resolve()
        for task, sub in jobs:
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", task):
                p.error("invalid task id")
            if args.out.is_relative_to(sub):
                p.error("output cannot be inside a submission")
        args.image_id = _docker("image", "inspect", "--format", "{{.Id}}", args.image)
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_id):
            p.error("expected a local Docker image")
        args.out.mkdir(mode=0o700, parents=True)
        _snapshot(args.grader.resolve(), args.out / "grader")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        p.error(f"invalid inputs or Docker configuration ({exc})")
    gpu = "gpu" in profiles
    # The UID mapping of a rootless daemon can preserve the host UID, or
    # map it to 0. Inspect a newly-created private directory inside Docker.
    probe = args.out / "identity"
    probe.mkdir(mode=0o700)
    preflight = ["--gpus", args.gpus] if gpu else []
    preflight += _bind(probe, "/identity")
    preflight += [
        "--entrypoint",
        "/opt/env/bin/python",
        args.image_id,
        "-c",
        (
            "import os; s=os.stat('/identity'); print(f'{s.st_uid}:{s.st_gid}', flush=True); "
            "from voltroll.doctor import main; raise SystemExit(main())"
        ),
    ]
    if gpu:
        preflight.append("--gpu")
    rc, elapsed = _run(preflight, args.out / "preflight.log", 300)
    if rc != 0:
        p.error("worker preflight failed, see preflight.log")
    with (args.out / "preflight.log").open() as f:
        args.uid = f.readline().strip()
    if not re.fullmatch("[0-9]+:[0-9]+", args.uid) or "65534" in args.uid.split(":"):
        p.error("Docker could not map the private output directory owner")
    report = {
        "schema": 1,
        "image_id": args.image_id,
        "grader_tree_sha256": _digest(args.out / "grader"),
        "profiles": profiles,
        "resident": args.resident,
        "sessions": [],
        "slots": args.slots,
        "preflight_s": elapsed,
        "timeout_s": args.timeout,
        "repeat": args.repeat,
        "pairs": [],
    }
    expected = len(jobs) * args.repeat
    for job, (task, sub) in enumerate(jobs, 1):
        digest = _digest(sub)
        with worker_session(args, sub, job, gpu, report):
            for turn in range(1, args.repeat + 1):
                root = args.out / f"{job:06d}" / f"{turn:03d}"
                root.mkdir(parents=True)
                order = profiles if (turn + job) % 2 == 0 else profiles[::-1]
                records = {}
                for profile in order:
                    if _digest(sub) != digest:
                        p.error("submission changed during study")
                    r = run_one(args, profile, task, sub, root / profile)
                    records[profile] = r
                    print(
                        f"Job {job} repeat {turn} {profile} {r['status']} {r['container_s']:.3f} s",
                        flush=True,
                    )
                    if (
                        _digest(sub) != digest
                        or _digest(args.out / "grader") != report["grader_tree_sha256"]
                    ):
                        p.error("inputs changed during study")
                runs = [records[k] for k in profiles]
                checks = pair(root, runs)
                report["pairs"].append(
                    dict(
                        job=job,
                        repeat=turn,
                        order=order,
                        task_id=task,
                        submission_sha256=digest,
                        runs=runs,
                        **checks,
                    )
                )
                report["summary"] = totals(report["pairs"], expected)
                write_json(args.out / "study.json", report)
                (args.out / "study.md").write_text(markdown(report))
                stage_csv(report, args.out / "stages.csv")
    report["study_s"] = time.monotonic() - started
    write_json(args.out / "study.json", report)
    (args.out / "study.md").write_text(markdown(report))
    print(json.dumps(report["summary"], allow_nan=False))
    if args.only:
        return int(any(p["runs"][0]["status"] != "passed" for p in report["pairs"]))
    return int(report["summary"]["matched"] != expected)


if __name__ == "__main__":
    raise SystemExit(main())
