#!/usr/bin/env python3
"""Compare stock and patched ngspice 47 on the same public SRAM .ic fixture."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from voltroll.bins import _SHA, _stage
from voltroll.profile import _trial

MODELS = {"nshort_model.32", "pshort_model.32"}
SIZES = (4, 8, 16, 32)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root, library, size):
    deck = root / f"array-{size}.cir"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("mismatch_example.py")),
            str(deck),
            "--sky130",
            str(library),
            "--rows",
            str(size),
            "--cols",
            str(size),
            "--seed",
            "42",
        ],
        check=True,
    )
    text = deck.read_text()
    transistors = re.findall(r"(?m)^X.*$", text)
    if (
        len(transistors) != 6 * size**2
        or text.count(".ic ") != size**2
        or any(
            not re.search(r" sky130_fd_pr__[np]fet_01v8 w=1 l=0\.15$", x)
            for x in transistors
        )
        or text.count(f'.lib "{library}" ss') != 1
    ):
        raise ValueError("unexpected fixture geometry, corner or initial conditions")
    return text


def phases(log):
    """Additional ngspice rusage counters that include the operating point."""
    stats = {}
    fields = {
        "all_analysis_s": "Total analysis time (seconds)",
        "all_matrix_load_s": "Matrix load time",
        "expansion_s": "Subckt and Param expansion time",
        "netlist_loading_s": "Netlist loading time",
    }
    for field, label in fields.items():
        hits = re.findall(rf"(?m)^{re.escape(label)}\s*=\s*(\S+)", log)
        if len(hits) != 1 or not math.isfinite(float(hits[0])) or float(hits[0]) < 0:
            raise ValueError("unexpected ngspice phase counters")
        stats[field] = float(hits[0])
    return stats


def single(executable, text, folder, timeout):
    # The profile runner resolves ngspice via PATH. Pin one executable per invocation.
    env = {"PATH": str(executable.parent) + os.pathsep + os.environ["PATH"]}
    with patch.dict(os.environ, env):
        if Path(shutil.which("ngspice") or ".").resolve() != executable:
            raise ValueError("unexpected ngspice binary")
        perf, raw, values = _trial(text, folder, timeout)
    if set(values) != {"sample"} or not math.isfinite(values["sample"]):
        raise ValueError("missing measurement")
    return {
        **perf,
        **raw,
        "sample_v": values["sample"],
        **phases((folder / "solver.log").read_text(errors="replace")),
    }


def equivalent(a, b):
    keys = (
        "waveform_sha256",
        "points",
        "vectors",
        "sample_v",
        "accepted",
        "rejected",
        "iterations",
        "equations",
        "total_nnz",
    )
    return all(k in a and k in b and a[k] == b[k] for k in keys)


def run_size(root, library, size, programs, pairs, timeout):
    text = fixture(root, library, size)
    report = {
        "size": size,
        "fets": size * size * 6,
        "initialized_nodes": size * size * 2,
        "deck_sha256": hashlib.sha256(
            text.replace(str(library), "SELECTED_LIBRARY").encode()
        ).hexdigest(),
        "runs": [],
    }
    for pair in range(pairs):
        order = ("stock", "rows") if pair % 2 == 0 else ("rows", "stock")
        for name in order:
            row = {"mode": name, "pair": pair + 1}
            try:
                row.update(
                    single(
                        programs[name], text, root / f"{size}-{pair}-{name}", timeout
                    )
                )
            except (
                subprocess.SubprocessError,
                ValueError,
                RuntimeError,
                OSError,
            ) as exc:
                row["failure"] = type(exc).__name__
            report["runs"].append(row)
            print(
                size,
                pair + 1,
                name,
                row.get("wall_s"),
                row.get("failure", "ok"),
                flush=True,
            )
    first = report["runs"][0]
    report["equal"] = all(equivalent(first, row) for row in report["runs"])
    if report["equal"]:
        median = {
            name: statistics.median(
                row["wall_s"] for row in report["runs"] if row["mode"] == name
            )
            for name in programs
        }
        report["median_wall_s"] = median
        report["ratio"] = median["stock"] / median["rows"]
    return report


def benchmark(lib, programs, pairs, timeout, output):
    if min(pairs, timeout) < 1 or digest(lib) != _SHA:
        raise ValueError("expected the pinned library and positive counts")
    if any(
        binary.name != "ngspice" or not os.access(binary, os.X_OK)
        for binary in programs.values()
    ):
        raise ValueError("provide executable ngspice paths")
    hashes = {key: digest(binary) for key, binary in programs.items()}
    if len(set(hashes.values())) != 2:
        raise ValueError("expected distinct stock and rows builds")
    report = {
        "ngspice_sha256": hashes,
        "pdk_sha256": _SHA,
        "models": sorted(MODELS),
        "pairs": pairs,
        "planned_sizes": list(SIZES),
        "timeout_s": timeout,
        "cases": [],
    }
    output.touch(exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="vr-rows-") as tmp:
        root = Path(tmp)
        _stage(lib, "ss", MODELS, root)
        for size in SIZES:
            case = run_size(root, root / "slim.lib", size, programs, pairs, timeout)
            report["cases"].append(case)
            report["complete"] = len(report["cases"]) == len(SIZES)
            report["all_equal"] = report["complete"] and all(
                c["equal"] for c in report["cases"]
            )
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stock", type=Path, required=True)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = benchmark(
        a.library.resolve(strict=True),
        {"stock": a.stock.resolve(strict=True), "rows": a.rows.resolve(strict=True)},
        a.pairs,
        a.timeout,
        a.output,
    )
    return 0 if report["all_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
