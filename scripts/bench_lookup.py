#!/usr/bin/env python3
"""Reproduce the public ngspice lookup comparison and larger CPU observations."""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

from scripts import bench_rows as b
from scripts.bench_spice import _check_grid

ABBA = ("rows", "indexed", "indexed", "rows")
PLANS = {
    "lookup": (
        (4, "full", ABBA),
        (16, "full", ABBA),
        (16, "selected", ABBA),
        (32, "selected", ABBA),
        (64, "selected", ("indexed",)),
    ),
    "large": ((48, "selected", ("rows",)), (64, "selected", ("rows",))),
}
SETTINGS = {
    "workload": "mismatch_example.py",
    "engine": "ngspice-47 KLU",
    "selected_models": sorted(b.MODELS),
    "seed": 42,
    "corner": "ss",
    "temperature_c": 125,
    "vdd": 1.6,
    "stop_ps": 60,
    "measure_ps": 45,
    "threads": 1,
}


def read_reference(path, rows_sha):
    """Accept only a validated 64-square rows observation with the same inputs."""
    report = json.loads(path.read_text())
    expected = {
        **SETTINGS,
        "configuration": "rows",
        "ngspice_sha256": rows_sha,
        "pdk_sha256": b._SHA,
    }
    cases = [case for case in report["cases"] if case["size"] == 64]
    if (
        any(report.get(k) != v for k, v in expected.items())
        or len(cases) != 1
        or any(
            cases[0].get(k) is not True
            for k in ("passed", "finite", "monotonic_time_grid")
        )
        or cases[0].get("measurements") != 1
    ):
        raise ValueError("invalid or incompatible rows reference")
    return cases[0]


def observe(binary, text, folder, timeout):
    try:
        perf = b.single(binary, text, folder, timeout)
        raw = folder / "all.raw"
        _check_grid(raw, perf, SETTINGS["stop_ps"])
        if re.search(
            "failed", (folder / "solver.log").read_text(errors="replace"), re.IGNORECASE
        ):
            raise ValueError("ngspice reported failure")
        return {
            **perf,
            "passed": True,
            "measurements": 1,
            "fp64_values": perf["vectors"] * perf["points"],
            "raw_bytes": raw.stat().st_size,
            "monotonic_time_grid": True,
            "finite": True,
        }
    except (subprocess.SubprocessError, ValueError, RuntimeError, OSError) as exc:
        return {"passed": False, "failure": type(exc).__name__}


def compare(case, reference):
    """Only matched interleaved runs yield a ratio. A lone run can be cross-checked."""
    runs = case["runs"]
    case["passed"] = all(r["passed"] for r in runs)
    if len(runs) == 1:
        case["equal"] = None
        if reference is not None:
            case["equal"] = case["deck_sha256"] == reference[
                "deck_sha256"
            ] and b.equivalent(runs[0], reference)
            case["passed"] &= case["equal"]
        return
    case["equal"] = case["passed"] and all(b.equivalent(runs[0], r) for r in runs)
    case["passed"] = case["equal"]
    if case["equal"]:
        median = {
            name: statistics.median(r["wall_s"] for r in runs if r["mode"] == name)
            for name in ("rows", "indexed")
        }
        case["median_wall_s"] = median
        case["ratio"] = median["rows"] / median["indexed"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="plan", required=True)
    for name, seconds in (("large", 350), ("lookup", 330)):
        p = commands.add_parser(name)
        for arg in ("rows", "library", "output"):
            p.add_argument("--" + arg, type=Path, required=True)
        p.add_argument(
            "--timeout", type=int, default=seconds, help="seconds per solver process"
        )
        if name == "lookup":
            p.add_argument("--indexed", type=Path, required=True)
            p.add_argument(
                "--large-reference",
                type=Path,
                help="compare the 64-square waveform to a previous large run",
            )
    args = parser.parse_args(argv)
    lib = args.library.resolve(strict=True)
    large = args.plan == "large"
    programs = {"rows": args.rows.resolve(strict=True)}
    if not large:
        programs["indexed"] = args.indexed.resolve(strict=True)
    if args.timeout < 1 or b.digest(lib) != b._SHA:
        parser.error("expected pinned SKY130 library and positive timeout")
    if any(p.name != "ngspice" or not os.access(p, os.X_OK) for p in programs.values()):
        parser.error("supply executable ngspice paths")
    hashes = {name: b.digest(path) for name, path in programs.items()}
    if len(set(hashes.values())) != len(programs):
        parser.error("supply distinct rows and indexed builds")
    reference = None
    if not large and args.large_reference:
        reference = read_reference(args.large_reference, hashes["rows"])
    report = {
        **SETTINGS,
        "configuration": "rows" if large else "rows vs indexed",
        "ngspice_sha256": hashes["rows"] if large else hashes,
        "pdk_sha256": b._SHA,
        "timeout_s": args.timeout,
        "cases": [],
        "complete": False,
        "passed": False,
    }
    if reference:
        report["large_reference_sha256"] = b.digest(args.large_reference)
    args.output.touch(exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="vr-lookup-") as tmp:
        root = Path(tmp)
        b._stage(lib, "ss", b.MODELS, root)
        for size, mode, order in PLANS[args.plan]:
            folder = root / f"{size}-{mode}"
            folder.mkdir()
            library = lib if mode == "full" else root / "slim.lib"
            text = b.fixture(folder, library, size)
            normalized = text.replace(str(library), mode.upper() + "_LIBRARY")
            case = {
                "size": size,
                "library": mode,
                "fets": 6 * size**2,
                "initialized_nodes": 2 * size**2,
                "deck_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
            }
            report["cases"].append(case)
            for i, name in enumerate(order):
                row = observe(programs[name], text, folder / str(i), args.timeout)
                print(
                    size,
                    mode,
                    name,
                    row.get("wall_s"),
                    row.get("failure", "ok"),
                    flush=True,
                )
                if large:
                    case.update(row)
                else:
                    case.setdefault("runs", []).append({"mode": name, **row})
                    if i + 1 == len(order):
                        compare(case, reference)
                report["complete"] = len(report["cases"]) == len(
                    PLANS[args.plan]
                ) and i + 1 == len(order)
                report["passed"] = report["complete"] and all(
                    c["passed"] for c in report["cases"]
                )
                args.output.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
