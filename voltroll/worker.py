"""Select a solver inside the VoltRoll Docker worker."""

import argparse
import os
import re
from pathlib import Path

from .cli import main as grade_main
from .cli import positive

PROFILES = ("stock", "indexed", "bins", "gpu", "xyce", "toronto")
PLUGIN = "/opt/voltroll/libvoltroll_cudss.so"


def settings(profile, task, threads, speculative):
    """Keep historical schedules separate from unchunked paired comparisons."""
    engine = "xyce" if profile == "xyce" else "ngspice"
    extra = []
    if profile == "toronto":
        match = re.search(r"(?:^|_)[ft]([1-5])_", task)
        if not match:
            raise ValueError("Cannot infer the worker family from this task ID")
        family = int(match[1])
        engine = "xyce" if family == 1 else "ngspice"
        threads = 2 if family == 4 else 1
        speculative = family == 2
        if family in (1, 3):
            extra.extend(["--chunk-size", "4"])
    if speculative:
        extra.append("--speculative-mc")
    if profile == "gpu":
        extra.extend(["--plugin", PLUGIN])
    if profile == "bins":
        extra.append("--model-bins")
    return ["--engine", engine, "--threads", str(threads), *extra]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("task_id")
    parser.add_argument("--slots", type=positive, required=True)
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--speculative-mc", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("/out/grade"))
    args = parser.parse_args(argv)
    if args.profile in ("stock", "toronto"):
        os.environ["PATH"] = "/opt/stock:" + os.environ["PATH"]
    options = settings(args.profile, args.task_id, args.threads, args.speculative_mc)
    return grade_main(
        [
            "grade",
            "--task-id",
            args.task_id,
            "--submission-dir",
            "/sub",
            "--slots",
            str(args.slots),
            "--work-dir",
            str(args.work_dir),
            *options,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
