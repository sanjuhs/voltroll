"""Replay one trusted, single-transient V3 Xyce deck. Never produces a grade."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import time
from pathlib import Path

# Xyce 7.10 transient factory. The iterative solvers can distribute the solve.
_SOLVERS = {"klu", "aztecoo", "belos"}
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_TEMP = re.compile(r"(?im)^[ \t]*\.temp\b[^\r\n]*")
_DEVICE = re.compile(r"(?im)^[ \t]*\.options?[ \t]+device\b[^\r\n]*\btemp\s*=")


def normalize_temperature(deck_text: str) -> str:
    """Map a single literal .temp to Xyce syntax. Preserve all other deck text."""
    temps = list(_TEMP.finditer(deck_text))
    devices = list(_DEVICE.finditer(deck_text))
    if len(temps) + len(devices) > 1:
        raise ValueError("ambiguous device temperature")
    if not temps:
        return deck_text
    line = temps[0]
    literal = re.fullmatch(
        rf"[ \t]*\.temp[ \t]+({_NUMBER})[ \t]*", line[0], re.IGNORECASE
    )
    if not literal or not math.isfinite(float(literal[1])):
        raise ValueError("expected one finite literal after .temp")
    return (
        deck_text[: line.start()]
        + ".options device temp="
        + literal[1]
        + deck_text[line.end() :]
    )


def expected_names(deck: str) -> set[str]:
    """Only the grader's single-analysis, one-result-per-name deck format."""
    names = set()
    transients = 0
    for raw in deck.splitlines()[1:]:  # SPICE title line
        fields = raw.lower().split()
        if not fields:
            continue
        if fields[0] == ".tran":
            transients += 1
        if fields[0] in {
            ".step",
            ".dc",
            ".ac",
            ".control",
            ".meas_cont",
            ".measure_cont",
        }:
            raise ValueError("expected a single Xyce transient")
        if fields[0] in {".measure", ".meas"}:
            if (
                len(fields) < 4
                or fields[1] != "tran"
                or not re.fullmatch(r"[a-z_]\w*", fields[2], re.ASCII)
                or fields[2] in names
                or "default_val" in raw.lower()
            ):
                raise ValueError("duplicate, ambiguous or unsupported .meas")
            names.add(fields[2])
    if transients != 1 or not names:
        raise ValueError("need exactly one .tran and at least one .meas tran")
    return names


def measurements(mt0: str, names: set[str]) -> dict[str, float]:
    """Require every expected name exactly once in the fresh Xyce .mt0 file."""
    values = {}
    for line in mt0.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(rf"\s*(\w+)\s*=\s*({_NUMBER})\s*", line)
        if not match or not math.isfinite(float(match[2])):
            raise ValueError("failed, invalid or nonfinite measurement")
        key = match[1].lower()
        if key in values or key not in names:
            raise ValueError("duplicate or unexpected measurement")
        values[key] = float(match[2])
    if values.keys() != names:
        raise ValueError("missing measurements")
    return values


def _dependencies(deck: str) -> dict[str, str]:
    hashes = {}
    for line in deck.splitlines()[1:]:
        mat = re.match(
            r"""(?i)^\s*\.(?:inc(?:lude)?|lib)\s+(?:"([^"]+)"|'([^']+)'|(\S+))""", line
        )
        if mat:
            path = Path(next(s for s in mat.groups() if s))
            if not path.is_absolute():
                raise ValueError("V3 .include and .lib paths must be absolute")
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _stats(log: str) -> dict:
    """Capture Xyce's reported timing and iteration fields, not inferred solver names."""
    stats = {}
    ranks = re.findall(r"(?m)^Timing summary of (\d+) processors?\s*$", log)
    if len(ranks) == 1:
        stats["processors"] = int(ranks[0])
    version = re.search(r"This is version (Xyce [^\n]+)", log)
    if version:
        stats["version"] = version[1].strip()
    for label, key in [
        ("Problem read in and set up time", "setup_s"),
        ("DCOP time", "dcop_s"),
        ("Transient Stepping time", "transient_s"),
        ("Total Linear Solution Time", "linear_s"),
        ("Total Residual Load Time", "residual_s"),
        ("Total Jacobian Load Time", "jacobian_s"),
        ("Number Successful Steps Taken", "steps"),
        ("Number Failed Steps Attempted", "rejected_steps"),
        ("Number Failed Linear Solves", "failed_linear_solves"),
        ("Number Linear Solves", "linear_solves"),
        ("Number Linear Solver Iterations", "linear_iterations"),
    ]:
        matches = re.findall(rf"{label}:\s*({_NUMBER})", log)
        if matches:  # last occurrence is Solution Summary
            stats[key] = float(matches[-1]) if key.endswith("_s") else int(matches[-1])
    # For MPI use the last (aggregate) timing table, last column = max rank wall.
    for label, key in [
        ("Netlist Import", "import"),
        ("Parse Context", "parse"),
        ("Distribute Devices", "distribute"),
        ("Instantiate", "instantiate"),
    ]:
        rows = re.findall(rf"(?m)^[ \t]*{label}\s+\d+([^\n]*)", log)
        if rows:
            fields = re.findall(rf"({_NUMBER})\s*\(", rows[-1])
            if fields:
                stats[key + "_max_wall_s"] = float(fields[-1])
    return stats


def _run(folder, deck, names, args, solver, ranks):
    folder.mkdir(mode=0o700)
    (folder / "input.cir").write_bytes(deck)
    cmd = [args.xyce, "-hspice-ext", "all"]
    if solver != "original":
        cmd += ["-linsolv", "KLU" if solver == "plugin" else solver.upper()]
    cmd.append("input.cir")
    if ranks > 1:
        launcher = [args.mpirun]
        if os.geteuid() == 0:
            launcher.append("--allow-run-as-root")
        cmd = (
            launcher + ["--bind-to", "none", "--oversubscribe", "-np", str(ranks)] + cmd
        )
    record = {
        "folder": folder.name,
        "requested": solver,
        "ranks": ranks,
        "command": cmd,
        "returncode": None,
        "status": "invalid",
    }
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OMP_THREAD_LIMIT="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    env.pop("VOLTROLL_LINEAR", None)
    if solver == "plugin":
        env["VOLTROLL_LINEAR"] = str(args.plugin)
    started = time.monotonic()
    logfile = folder / "xyce.log"
    try:
        with logfile.open("xb") as stream:
            proc = subprocess.Popen(
                cmd,
                cwd=folder,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
            try:
                record["returncode"] = proc.wait(timeout=args.timeout)
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
    except subprocess.TimeoutExpired:
        record["status"] = "timeout"
    except OSError as exc:
        record["error"] = str(exc)
    finally:
        record["wall_s"] = time.monotonic() - started
    if record["returncode"] != 0:
        return record, None
    log = logfile.read_text(errors="replace")
    stats = record["stats"] = _stats(log)
    try:
        if solver == "plugin":
            counts = re.findall(
                r"voltroll_linear accepted=(\d+) fallback=(\d+) rejected=(\d+)", log
            )
            if len(counts) != 1:
                raise ValueError("plugin use not confirmed")
            stats["plugin"] = dict(
                zip(("accepted", "fallback", "rejected"), map(int, counts[0]))
            )
            if stats["plugin"]["rejected"]:
                raise ValueError("plugin failed residual check")
            if not stats["plugin"]["accepted"]:
                raise ValueError("plugin use not confirmed")
            if stats["plugin"]["fallback"]:
                raise ValueError("plugin fell back to CPU")
        if stats.get("processors") != ranks:
            raise ValueError("Xyce processor count not confirmed")
        if "End of Xyce(TM) Simulation" not in log or "Unrecognized dot line" in log:
            raise ValueError("incomplete simulation or ignored directive")
        vals = measurements((folder / "input.cir.mt0").read_text(), names)
        # The grader consumes stdout. Reject disagreement with the machine file.
        echoed = []
        for line in log.splitlines():
            m = re.match(r"^\s*(\w+)\s*=\s*(\S+)", line)
            if m and m[1].lower() in names:
                if "failed" in line.lower():
                    raise ValueError("failed stdout measurement")
                echoed.append(m[1] + "=" + m[2])
        if vals != measurements("\n".join(echoed), names):
            raise ValueError("stdout differs from .mt0")
    except (OSError, ValueError) as exc:
        record["error"] = str(exc)
        return record, None
    return record, vals


def sweep(args):
    raw = args.deck.read_bytes()
    text = normalize_temperature(raw.decode())
    deck = text.encode()
    names = expected_names(text)
    inputs = _dependencies(text)
    report = {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "replay_sha256": hashlib.sha256(deck).hexdigest(),
        "translated_temp": raw != deck,
        "direct_inputs": inputs,
        "n_measures": len(names),
        "timeout_s": args.timeout,
        "runs": [],
        "complete": False,
    }
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    summary = args.out / "summary.json"

    def save():
        temp = summary.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(summary)

    save()
    baseline = (args.baseline, 1)
    config = list(
        dict.fromkeys([baseline] + [(s, r) for s in args.solvers for r in args.ranks])
    )
    if args.plugin:
        config.append(("plugin", 1))
        report["plugin_sha256"] = hashlib.sha256(args.plugin.read_bytes()).hexdigest()
    reference = None
    for i in range(args.repeat):
        for solver, ranks in config if i % 2 == 0 else reversed(config):
            folder = args.out / f"{i + 1:02d}-{solver}-{ranks}"
            rec, vals = _run(folder, deck, names, args, solver, ranks)
            report["runs"].append(rec)
            if inputs != _dependencies(text):
                rec.update(status="invalid", error="direct input changed")
                save()
                return False
            if vals is not None:
                if len(report["runs"]) == 1:
                    reference = vals
                    rec["status"] = "reference"
                elif reference is None:
                    rec["status"] = "unverified"
                else:
                    rec["different"] = sum(vals[k] != reference[k] for k in names)
                    rec["status"] = "mismatch" if rec["different"] else "match"
            save()
            print(f"{folder.name} {rec['wall_s']:.3f} s {rec['status']}", flush=True)
    report["complete"] = True
    acceptable = {"match", "reference"}
    medians = {}
    for solver, ranks in config:
        rows = [
            r for r in report["runs"] if (r["requested"], r["ranks"]) == (solver, ranks)
        ]
        if all(r["status"] in acceptable for r in rows):
            medians[f"{solver}-{ranks}"] = statistics.median(r["wall_s"] for r in rows)
    report["matching_median_wall_s"] = medians
    report["all_match"] = all(r["status"] in acceptable for r in report["runs"])
    save()
    return report["all_match"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new private directory")
    parser.add_argument("--xyce", default="Xyce")
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument(
        "--plugin", type=Path, help="trusted shared library for patched Xyce KLU"
    )
    parser.add_argument("--baseline", default="original", choices=["original", "klu"])
    parser.add_argument("--ranks", default="1,2,4")
    parser.add_argument("--solvers", default="klu,aztecoo,belos")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args(argv)
    try:
        if args.plugin:
            args.plugin = args.plugin.resolve(strict=True)
        args.ranks = [int(n) for n in args.ranks.split(",")]
        args.solvers = args.solvers.lower().split(",")
        if not set(args.solvers) <= _SOLVERS or min(args.ranks) < 1:
            raise ValueError("expected klu,aztecoo,belos and positive rank counts")
        if args.repeat < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("repeat and timeout must be positive")
        for key in ["xyce"] + (["mpirun"] if max(args.ranks) > 1 else []):
            exe = shutil.which(getattr(args, key))
            if not exe:
                raise ValueError(f"missing executable for --{key}")
            setattr(args, key, str(Path(exe).absolute()))
        return 0 if sweep(args) else 1
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
