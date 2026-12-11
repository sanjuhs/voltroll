"""Compare two trusted private ngspice replays without printing signal data."""

import argparse
import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path

from .pivot import with_pivot

_TEMP = re.compile(r"^(t1_p\d+|t2_\d+x\d+|t3_adc|t4_cim|t5_adder)_[a-z0-9_]{8}$")
_LIB = re.compile(r'(?im)^\.lib[ \t]+"[^"\n]+"[ \t]+(\w+)[ \t]*$')
_INC = re.compile(r'(?im)^\.include[ \t]+"([^"\n]+)"[ \t]*$')


def _require(ok):
    if not ok:
        raise ValueError("inconsistent or incomplete replay")


def _unique(pairs):
    _require(len(dict(pairs)) == len(pairs))
    return dict(pairs)


def _json(text):
    obj = json.loads(text, object_pairs_hook=_unique)
    _require(isinstance(obj, dict))
    return obj


def _number(x):
    _require(type(x) in (int, float) and math.isfinite(x))
    return x


def _canonical(directory, root):
    """Ignore only the grader's random run suffix. Bind original decks to PEX bytes."""
    path = directory.relative_to(root)
    key = (_TEMP.sub(r"\1", path.parts[0]), *path.parts[1:])
    decks = list(directory.glob("tb*.spice"))
    _require(len(decks) == 1)
    text = decks[0].read_text()
    prior = directory / "before-pivot.cir"
    if prior.exists():
        before = prior.read_text()
        _require(with_pivot(before) == text)
        text = before
    original = directory / "original.cir"
    if original.exists():
        before = original.read_text()
        _require(len(_LIB.findall(text)) == len(_LIB.findall(before)) == 1)
        _require(_LIB.sub(r".lib \1", text) == _LIB.sub(r".lib \1", before))
        text = before

    def dependency(match):
        include = Path(match[1]).resolve(strict=True)
        _require(include.is_relative_to(root))
        return ".include " + hashlib.sha256(include.read_bytes()).hexdigest()

    _require(len(_INC.findall(text)) == len(re.findall(r"(?im)^\s*\.inc\w*\b", text)))
    identity = hashlib.sha256(_INC.sub(dependency, text).encode()).hexdigest()
    return key, identity, text


def _log(directory):
    log = (directory / "solver.log").read_text()
    _require(
        "Using KLU as Direct Linear Solver" in log
        and re.search(r"No\. of Data Rows\s*:\s*[1-9]", log)
    )
    _require(not re.search(r"(?i)aborted|timestep too small|error:|failed", log))
    return log


def _sweep(directory, text):
    """Require the complete SRAM Vq grid and the single printed current column."""
    dc = [
        line.lower().split()
        for line in text.splitlines()
        if line.lower().startswith(".dc")
    ]
    prints = [
        line.lower().split()
        for line in text.splitlines()
        if line.lower().startswith(".print")
    ]
    _require(
        len(dc) == 1
        and len(dc[0]) == 5
        and dc[0][:3] == [".dc", "vq", "0"]
        and dc[0][-1] == "0.002"
    )
    _require(
        prints == [[".print", "dc", "i(vq)"]]
        and not re.search(r"(?im)^\s*\.(tran|meas)", text)
    )
    _require(re.fullmatch(r"\d{1,2}\.\d{4}", dc[0][3]))
    expected = int(Decimal(dc[0][3]) // Decimal("0.002")) + 1
    log = _log(directory)
    _require(
        expected >= 100
        and re.findall(r"No\. of Data Rows\s*:\s*(\d+)", log) == [str(expected)]
    )
    _require(re.search(r"(?im)^Index\s+v-sweep\s+vq#branch\b", log))
    values = {}
    for line in log.splitlines():
        parts = line.split()
        if parts and parts[0].isdigit():
            idx = len(values)
            _require(len(parts) == 3 and parts[0] == str(idx))
            _require(_number(float(parts[1])) == float(Decimal(idx) * Decimal("0.002")))
            _number(float(parts[2]))
            values[idx] = (parts[1], parts[2])
    _require(len(values) == expected)
    return values


def _values(directory, text):
    names = re.findall(r"(?im)^\s*\.meas(?:ure)?\s+tran\s+(\w+)\s+", text.lower())
    _require(names and len(names) == len(set(names)))
    _require(len(names) == len(re.findall(r"(?im)^\s*\.meas(?:ure)?\b", text)))
    _require(len(re.findall(r"(?im)^\s*\.tran\b", text)) == 1)
    values = _json((directory / "values.json").read_text())
    _require(set(names) == values.keys())
    log = _log(directory)
    found = {}
    for name, token in re.findall(r"(?m)^[ \t]*(\w+)[ \t]*=[ \t]*(\S+)", log.lower()):
        if name in values:
            _require(name not in found and _number(values[name]) == float(token))
            found[name] = values[name]
    _require(found == values)
    return found


def _load(root):
    result = _json((root / "result.json").read_text())
    config = result["voltroll"]
    records = [_json(x) for x in (root / "timings.jsonl").read_text().splitlines()]
    stages = [r["stage"] for r in records]
    _require(
        stages[0] == "start"
        and stages[-1] == "grade"
        and stages.count("grade") == stages.count("start") == 1
    )
    start, grade = records[0], records[-1]
    _require(config["engine"] == start["engine"] == "ngspice")
    _require(
        config["grader_sha256"] == start["grader_sha256"]
        and re.fullmatch("[0-9a-f]{64}", config["grader_sha256"])
    )
    _require(not start.get("chunk_size") and not config.get("chunk_size"))
    _require(type(result["passed"]) is bool and grade["passed"] is result["passed"])
    _require(isinstance(result["task_id"], str) and result["task_id"].strip())
    if config.get("plugin_sha256"):
        _require(grade["accepted"] > 0)
    elapsed = _number(grade["wall_s"])
    _require(elapsed > 0)
    for row in records[1:-1]:
        if "rc" in row:
            _require(type(row["rc"]) is int and row["rc"] == 0)
        _require(row.get("cache", "off") in ("off", "miss"))
        _require(
            _number(row["start_s"]) >= 0
            and _number(row["wall_s"]) >= 0
            and row["start_s"] + row["wall_s"] <= elapsed + 1e-6
        )
    sims = [r for r in records if r["stage"] == "simulation"]
    solvers = [r for r in records if r["stage"] == "ngspice"]
    _require(sims and len(solvers) >= len(sims))
    _require(len(solvers) <= len(sims) + stages.count("model_bins"))
    _require(
        stages.count("model_bins")
        == len(list(root.rglob("original.cir")))
        + sum(
            row["stage"] == "model_bins" and row.get("selected") is False
            for row in records
        )
    )
    _require(all(s["rc"] == 0 and s["wall_s"] > 0 for s in sims + solvers))
    _require(all(type(s["dc"]) is bool and s["cache"] in ("off", "miss") for s in sims))
    dirs = {p.parent for p in root.rglob("solver.log")}
    dc_dirs = {p.parent for p in root.rglob("tb_snm.spice")}
    _require(
        len(dirs) == len(sims)
        and dc_dirs <= dirs
        and len(dc_dirs) == sum(s["dc"] for s in sims)
    )
    _require(dirs - dc_dirs == {p.parent for p in root.rglob("values.json")})
    _require(dirs == {p.parent for p in root.rglob("tb*.spice")})
    pivot_dirs = {p.parent for p in root.rglob("before-pivot.cir")}
    pivot_rows = [r for r in records if r["stage"] == "klu_pivot"]
    _require(config.get("klu_pivot", False) == start.get("klu_pivot", False))
    _require(pivot_dirs <= dirs - dc_dirs)
    if config.get("klu_pivot"):
        _require(len(pivot_rows) == len(dirs - dc_dirs))
        _require(all(type(r["applied"]) is bool for r in pivot_rows))
        _require(
            len(pivot_dirs)
            == sum(r["applied"] for r in pivot_rows)
            == config["pivot_applied"]
            == grade["pivot_applied"]
        )
    else:
        _require(not pivot_dirs and not pivot_rows)
    data = {}
    for directory in dirs:
        key, identity, text = _canonical(directory, root)
        _require(key not in data)
        reader = _sweep if directory in dc_dirs else _values
        data[key] = (identity, reader(directory, text))
    metrics = {
        "elapsed_s": elapsed,
        "simulations": len(sims),
        "dc_sweeps": len(dc_dirs),
        "dc_points": sum(len(v) for _, v in data.values() if 0 in v),
        "simulation_wall_sum_s": math.fsum(r["wall_s"] for r in sims),
        "ngspice_calls": len(solvers),
        "ngspice_wall_sum_s": math.fsum(r["wall_s"] for r in solvers),
    }
    return (result["task_id"], config["grader_sha256"], result["passed"]), data, metrics


def compare(baseline: Path, trial: Path):
    """Require exact numeric equality at the solver's recorded precision."""
    _require(not baseline.samefile(trial))
    identifier, ref, first = _load(baseline.resolve())
    other, actual, second = _load(trial.resolve())
    _require(identifier == other and ref.keys() == actual.keys())
    different = 0
    count = 0
    for key, (identity, values) in ref.items():
        token, test = actual[key]
        _require(token == identity and test.keys() == values.keys())
        count += len(values)
        different += sum(test[k] != v for k, v in values.items())
    return {
        "equal": different == 0,
        "verdict": identifier[-1],
        "measurements": count,
        "different": different,
        "baseline": first,
        "trial": second,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.baseline, args.trial)
    except (
        ValueError,
        OSError,
        TypeError,
        IndexError,
        KeyError,
        OverflowError,
        AttributeError,
    ):
        parser.error("inconsistent, incomplete or unsupported replay receipts")
    print(json.dumps(report, allow_nan=False))
    return 0 if report["equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
