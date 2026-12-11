"""Profile one trusted extracted ngspice transient with and without model selection."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

from .bins import _INIT, _raw
from .cli import checked_values, positive
from .pivot import with_pivot
from .specialize import _INCLUDE, specialize
from .xyce import expected_names

_FIELDS = {
    "equations": "Circuit Equations",
    "total_nnz": "Circuit total non-zeroes",
    "accepted": "Accepted timepoints",
    "rejected": "Rejected timepoints",
    "iterations": "Transient iterations",
    "analysis_s": "Transient analysis time",
    "load_s": "Transient load time",
    "factor_s": "Transient factor time",
    "solve_s": "Transient solve time",
}


def stats(log):
    result = {}
    if (
        "ngspice-47 done" not in log
        or "Using KLU as Direct Linear Solver" not in log
        or re.search(r"(?i)error:|aborted|timestep too small", log)
    ):
        raise ValueError("incomplete ngspice 47 KLU run")
    for name, label in _FIELDS.items():
        matches = re.findall(rf"(?m)^{re.escape(label)}[ \t]*=[ \t]*(\S+)", log)
        if len(matches) != 1:
            raise ValueError(f"expected one {label}")
        value = (float if name.endswith("_s") else int)(matches[0])
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid rusage data")
        result[name] = value
    if min(result[k] for k in ("equations", "accepted", "iterations", "total_nnz")) < 1:
        raise ValueError("empty analysis")
    return result


def _trial(text, directory, timeout):
    directory.mkdir()
    (directory / ".spiceinit").write_text(_INIT)
    profile = (
        text.rstrip()[:-4]
        + ".control\nrun\nrusage all\nwrite all.raw all\nquit\n.endc\n.end\n"
    )
    (directory / "deck.cir").write_text(profile)
    env = dict(
        os.environ,
        HOME=str(directory),
        OMP_NUM_THREADS="1",
        OMP_THREAD_LIMIT="1",
        VOLTROLL_LINEAR="",
        NGSPICE_MEAS_PRECISION="15",
    )
    t0 = time.perf_counter()
    with (directory / "solver.log").open("x") as logfile:
        subprocess.run(
            ["ngspice", "-b", "deck.cir"],
            cwd=directory,
            env=env,
            check=True,
            stdout=logfile,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    wall = time.perf_counter() - t0
    log = (directory / "solver.log").read_text(errors="replace").replace("\r", "\n")
    usage = stats(log)
    raw = _raw(directory / "all.raw")
    if raw["points"] != usage["accepted"]:
        raise ValueError("raw sample count does not match accepted steps")
    return {"wall_s": wall, **usage}, raw, checked_values(text, log)


def profile(deck, output, pairs=1, timeout=900, *, klu_pivot=False):
    text = deck.read_text()
    if min(pairs, timeout) < 1 or not text.rstrip().lower().endswith("\n.end"):
        raise ValueError("need a complete transient, positive pair count and timeout")
    expected_names(text)
    output = output.resolve()
    output.mkdir(mode=0o700, parents=True)
    start = time.perf_counter()
    trial = specialize(text, output / "models")
    probe = time.perf_counter() - start
    if klu_pivot:
        text, trial = with_pivot(text), with_pivot(trial)
    pex = Path(_INCLUDE.findall(text)[0])
    digest = hashlib.sha256(pex.read_bytes()).hexdigest()
    results = []
    ref = None
    for i in range(pairs):
        order = ("stock", "selected") if i % 2 == 0 else ("selected", "stock")
        for name in order:
            if hashlib.sha256(pex.read_bytes()).hexdigest() != digest:
                raise ValueError("changed PEX")
            code = trial if name == "selected" else text
            perf, raw, values = _trial(code, output / f"{i}-{name}", timeout)
            if ref is None:
                ref = raw, values
            if ref != (raw, values):
                raise ValueError("waveform or measurement mismatch")
            results.append(dict(mode=name, **perf))
    medians = {
        name: statistics.median(r["wall_s"] for r in results if r["mode"] == name)
        for name in ("stock", "selected")
    }
    report = dict(
        klu_pivot=klu_pivot,
        measurements=len(values),
        pex_sha256=digest,
        deck_sha256=hashlib.sha256(text.encode()).hexdigest(),
        probe_s=probe,
        median_wall_s=medians,
        runs=results,
        **raw,
    )
    (output / "verified.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "verified.cir").write_text(trial)
    (output / ".spiceinit").write_text(_INIT)
    return report


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=positive, default=1)
    parser.add_argument(
        "--timeout", type=positive, default=900, help="per process, seconds"
    )
    parser.add_argument(
        "--klu-pivot", action="store_true", help="use PIVREL=0.1 on both arms"
    )
    args = parser.parse_args()
    report = profile(
        args.deck, args.out, args.pairs, args.timeout, klu_pivot=args.klu_pivot
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
