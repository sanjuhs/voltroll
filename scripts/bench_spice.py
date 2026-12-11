#!/usr/bin/env python3
"""One-process-at-a-time SKY130A transient comparison on public synthetic circuits."""

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from voltroll.bins import _INIT, _SHA, _raw
from voltroll.cli import checked_values
from voltroll.specialize import dimensions, specialize

CORNERS = (("tt", 27), ("ss", 125), ("ff", -40))
FAMILIES = ("inverters", "differential", "track_hold", "ring", "mirror", "sram")
OPTIONS = ".option klu method=gear reltol=2e-3 abstol=1e-12 vntol=1e-6"


def cases():
    for i, family in enumerate(FAMILIES):
        for j, (corner, temp) in enumerate(CORNERS):
            yield {
                "family": family,
                "corner": corner,
                "temp_c": temp,
                "variant": j,
                "vdd": (1.8, 1.6, 1.75)[j],
                "sigma_mv": (0, 10, 20)[(i + j) % 3],
                "seed": 700 + 3 * i + j,
                "first": "stock" if (i + j) % 2 == 0 else "staged",
            }


def run_plan():
    """Counterbalance both method orders for every circuit and corner."""
    for seed in (783, 784):
        plan = list(cases())
        random.Random(seed).shuffle(plan)
        for case in plan:
            if seed == 784:
                case["first"] = "staged" if case["first"] == "stock" else "stock"
            yield case


def generate(case):
    """Build one flat subcircuit and a separate set of stimulus lines."""
    rng = random.Random(case["seed"])
    family = case["family"]
    j = case["variant"]
    vdd = case["vdd"]
    body = []
    drive = []
    count = 0

    def fet(kind, d, g, s, w, length=0.15):
        nonlocal count
        if case["sigma_mv"]:
            body.append(
                f"Voff{count} {g} g{count} DC {rng.gauss(0, case['sigma_mv'] / 1000):.8f}"
            )
            g = f"g{count}"
        bulk = "vdd" if kind == "p" else "0"
        body.append(
            f"X{count} {d} {g} {s} {bulk} sky130_fd_pr__{kind}fet_01v8 w={w:.6g} l={length:.6g}"
        )
        count += 1

    def inv(src, dst, n, p):
        fet("n", dst, src, "0", n)
        fet("p", dst, src, "vdd", p)

    if family == "inverters":
        ports = "i y"
        stop = 1200 + 500 * j
        drive.append(f"Vi i 0 pulse(0 {vdd} 40p 20p 20p 440p 1n)")
        prev = "i"
        for k in range(1 + j * 3):
            node = "y" if k == j * 3 else f"z{k}"
            inv(prev, f"d{k}", 0.42 * (k + 1), 0.84 * (k + 1))
            body += [f"R{k} d{k} {node} {10 + 25 * k}", f"C{k} {node} 0 {4 + 2 * k}f"]
            prev = node
    elif family == "differential":
        ports = "p m y"
        stop = 3600 + 900 * j
        drive += ["Vp p 0 SIN(0.95 0.075 500Meg)", "Vm m 0 SIN(0.95 -0.075 500Meg)"]
        for node, gate in (("y", "p"), ("yb", "m")):
            fet("n", node, gate, "tail", 1.25 + 0.55 * j, 0.25 + 0.1 * j)
            body += [f"R{node} vdd {node} {10 + 2 * j}k", f"C{node} {node} 0 25f"]
        body.append("Rt tail 0 5k")
    elif family == "track_hold":
        ports = "sig en eb y"
        stop = 5000 + 1000 * j
        drive += [
            "Vs sig 0 SIN(0.8 0.55 375Meg)",
            f"Ve en 0 PULSE(0 {vdd} 100p 20p 20p 650p 1500p)",
            f"Veb eb 0 PULSE({vdd} 0 100p 20p 20p 650p 1500p)",
        ]
        fet("n", "y", "en", "sig", 0.6 * (1 + j))
        fet("p", "y", "eb", "sig", 1.3 * (1 + j))
        body += [f"Ch y 0 {30 + 50 * j}f", "Rleak y 0 100Meg"]
    elif family == "ring":
        ports = "y"
        stop = 4000 + 1000 * j
        prev = "y"
        for k in range(3 + 2 * j):
            node = "y" if k == 2 + 2 * j else f"z{k}"
            inv(prev, node, 0.5 + 0.25 * j, 1.0 + 0.5 * j)
            body.append(f"C{k} {node} 0 {2 + 3 * j}f")
            prev = node
        drive.append(".ic v(y)=0")
    elif family == "mirror":
        ports = "ref y"
        stop = 2200 + 400 * j
        drive.append(f"Vr ref 0 PULSE(0.7 {vdd} 200p 300p 250p 900p 2200p)")
        body += ["Rref ref bias 10k", "Rload vdd y 6k", "Cl y 0 32f"]
        fet("n", "bias", "bias", "0", 0.75, 0.5 + j * 0.35)
        fet("n", "y", "bias", "0", 0.75 * (1 + j), 0.5 + j * 0.35)
    elif family == "sram":
        ports = "wl y"
        stop = 1200 + 600 * j
        drive += [f"Vw wl 0 PULSE(0 {vdd} 160p 30p 30p 460p 1100p)", f".ic v(y)={vdd}"]
        for c in range((1, 4, 8)[j]):
            q = "y" if not c else f"q{c}"
            bar = f"bar{c}"
            inv(bar, q, 1.1, 0.55)
            inv(q, bar, 1.1, 0.55)
            for node in (q, bar):
                fet("n", node, "wl", "b" + node, 0.48 + 0.05 * j)
                body += [
                    f"R{node} vdd b{node} 450",
                    f"C{node} b{node} 0 30f",
                    f"Cs{node} {node} 0 4f",
                ]
    else:
        raise ValueError("unknown circuit")
    nodes = f"vdd {ports} dut"
    pex = "\n".join([f".subckt dut vdd {ports}", *body, ".ends dut", ""])
    stimulus = [f"Vdd vdd 0 {vdd}", *drive, f"Xdut {nodes}", f".tran 2p {stop}p 0 5p"]
    for idx in range(1, 6):
        stimulus.append(f".meas tran y{idx} find v(y) at={stop * idx / 6:.8f}p")
    return pex, stimulus, count, stop


def _check_grid(raw, shape, stop):
    header, _, data = raw.read_bytes().partition(b"Binary:\n")
    labels = [line.split() for line in header.split(b"Variables:\n")[-1].splitlines()]
    if (
        len(labels) != shape["vectors"]
        or labels[0][1:] != [b"time", b"time"]
        or any(len(f) != 3 or int(f[0]) != i for i, f in enumerate(labels))
        or len({f[1] for f in labels}) != len(labels)
    ):
        raise ValueError("bad raw variable names")
    stride = 8 * len(labels)
    t = [struct.unpack_from("d", data, k)[0] for k in range(0, len(data), stride)]
    if (
        len(t) < 2
        or t[0] != 0
        or any(b <= a for a, b in itertools.pairwise(t))
        or not math.isclose(t[-1], stop * 1e-12, rel_tol=1e-10)
    ):
        raise ValueError("incomplete time grid")


def _simulate(folder, deck, stop, record):
    folder.mkdir()
    (folder / ".spiceinit").write_text(_INIT)
    control = ".control\nrun\nwrite all.raw all\nquit\n.endc\n.end\n"
    (folder / "case.cir").write_text(deck.removesuffix(".end\n") + control)
    start = time.perf_counter()
    proc = subprocess.run(
        ["ngspice", "-b", "case.cir"],
        cwd=folder,
        timeout=180,
        env=dict(
            os.environ,
            HOME=str(folder),
            OMP_THREAD_LIMIT="1",
            VOLTROLL_LINEAR="",
            NGSPICE_MEAS_PRECISION="15",
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    record.update(seconds=time.perf_counter() - start, exit_code=proc.returncode)
    log = proc.stdout + "\n" + proc.stderr
    if (
        proc.returncode
        or "Using KLU as Direct Linear Solver" not in log
        or "ngspice-47 done" not in log
        or re.search(
            r"(?i)aborted|error:|timestep too small|failed|unknown parameter", log
        )
    ):
        raise ValueError("solver error")
    values = checked_values(deck, log)
    raw = folder / "all.raw"
    info = _raw(raw)
    _check_grid(raw, info, stop)
    record.update(info, measures=values)


def run_case(case, library, scratch):
    pex, stimulus, fets, stop = generate(case)
    circuit = scratch / "device.spice"
    circuit.write_text(pex)
    text = "\n".join(
        [
            "* synthetic BSIM4 transient",
            f'.lib "{library}" {case["corner"]}',
            f".temp {case['temp_c']}",
            OPTIONS,
            f'.include "{circuit}"',
            *stimulus,
            ".end",
            "",
        ]
    )
    row = {
        **case,
        "fets": fets,
        "stop_ps": stop,
        "geometries": len(dimensions(pex)),
        "fixture_sha256": hashlib.sha256(
            (pex + "\n".join(stimulus)).encode()
        ).hexdigest(),
    }
    order = ("stock", "staged") if case["first"] == "stock" else ("staged", "stock")
    for key in order:
        row[key] = {}
        try:
            deck = text
            if key == "staged":
                start = time.perf_counter()
                try:
                    deck = specialize(text, scratch / "models")
                finally:
                    row["probe_stage_s"] = time.perf_counter() - start
            _simulate(scratch / key, deck, stop, row[key])
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            row[key]["failure"] = type(exc).__name__
            print(case["family"], case["corner"], key, type(exc).__name__, flush=True)
    row["equal"] = all("failure" not in row[k] for k in order) and all(
        row["stock"][field] == row["staged"][field]
        for field in ("measures", "vectors", "points", "waveform_sha256")
    )
    if row["equal"]:
        row["candidate_s"] = row["probe_stage_s"] + row["staged"]["seconds"]
        row["ratio"] = row["stock"]["seconds"] / row["candidate_s"]
    return row


def summarize(rows):
    good = [r for r in rows if r["equal"]]
    s = {
        "planned_pairs": 2 * len(FAMILIES) * len(CORNERS),
        "cases": len({(r["family"], r["corner"]) for r in rows}),
        "pairs": len(rows),
        "matched": len(good),
        "failed": len(rows) - len(good),
    }
    if len(good) == len(rows) == s["planned_pairs"]:
        s["fp64_values"] = sum(
            r["stock"]["vectors"] * r["stock"]["points"] for r in rows
        )
        s["measures"] = sum(len(r["stock"]["measures"]) for r in rows)
        for k, values in {
            "stock_s": [r["stock"]["seconds"] for r in rows],
            "probe_stage_s": [r["probe_stage_s"] for r in rows],
            "staged_process_s": [r["staged"]["seconds"] for r in rows],
            "candidate_s": [r["candidate_s"] for r in rows],
            "ratio": [r["ratio"] for r in rows],
        }.items():
            s[k] = {
                "min": min(values),
                "median": statistics.median(values),
                "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
                "max": max(values),
            }
            if k != "ratio":
                s[k]["sum"] = math.fsum(values)
        s["ratio_of_sums"] = s["stock_s"]["sum"] / s["candidate_s"]["sum"]
        for order in ("stock", "staged"):
            subset = [r for r in rows if r["first"] == order]
            s[order + "_first_ratio"] = math.fsum(
                r["stock"]["seconds"] for r in subset
            ) / math.fsum(r["candidate_s"] for r in subset)
        waveforms = {}
        for r in rows:
            waveforms.setdefault((r["family"], r["corner"]), set()).add(
                r["stock"]["waveform_sha256"]
            )
        s["reproducible_cases"] = sum(len(hashes) == 1 for hashes in waveforms.values())
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lib = args.library.resolve(strict=True)
    if hashlib.sha256(lib.read_bytes()).hexdigest() != _SHA:
        parser.error("requires the pinned SKY130A combined library")
    binary = shutil.which("ngspice")
    if not binary:
        parser.error("requires ngspice 47")
    report = {
        "engine": "ngspice 47 KLU",
        "binary_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "library_sha256": _SHA,
        "rows": [],
    }
    if args.output.exists():
        parser.error("use a new output file")
    args.output.touch(exist_ok=False)
    for case in run_plan():
        with tempfile.TemporaryDirectory(prefix="vr-spice-") as tmp:
            row = run_case(case, lib, Path(tmp))
        report["rows"].append(row)
        print(
            case["family"], case["corner"], row["equal"], row.get("ratio"), flush=True
        )
        report["summary"] = summarize(report["rows"])
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
