"""Summarize elapsed stage times from a private V3 grade without exposing inputs."""

import argparse
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

_PHYSICAL = {
    "magic_drc": "Magic full DRC",
    "klayout": "KLayout MR DRC",
    "magic_ant": "Magic antenna",
    "magic_lvs": "Magic LVS extraction",
    "netgen": "Netgen LVS comparison",
    "magic_pex": "Magic RC extraction",
}
_SOLVES = {
    "svnm": "SPICE read SVNM",
    "pvt": "SPICE PVT and carry",
    "mc": "SPICE Monte Carlo",
    "liberty": "SPICE Liberty",
    "spice_other": "SPICE without phase labels",
}
_TOOLS = {
    "compile": "Python compiler",
    **_PHYSICAL,
    **_SOLVES,
    "model_probe": "SPICE model probe",
    "yosys": "Yosys synthesis",
    "openroad": "OpenROAD placement and routing",
    "other": "Other subprocess",
}
_LABELS = {
    **_TOOLS,
    "physical": "All physical checks",
    "spice": "All solver processes",
    "queue": "Solver slot wait",
    "model_bins": "Model selection including probes",
    "klu_pivot": "KLU pivot preparation",
    "physical_replay": "Physical checks including cache access",
    "simulation": "Simulation including queue and validation",
}


def phase(work_dir: Path) -> str:
    """Emit only a controlled label, even for arbitrary directory names."""
    if work_dir.name == "probe" and work_dir.parent.name == "models":
        return "model_probe"
    if re.fullmatch(r"c\d+", work_dir.name):
        work_dir = work_dir.parent
    if work_dir.name == "sim" and re.fullmatch(r"mc_\d+", work_dir.parent.name):
        return "mc"
    if work_dir.name == "snm_sim":
        return "svnm"
    if re.fullmatch(r"lib_chk_\d+", work_dir.name):
        return "liberty"
    if re.fullmatch(r"sim_(?:(?:tt|ss|ff)(?:_c\d+)?|ss_carry)", work_dir.name):
        return "pvt"
    return "spice_other"


def _seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid timestamp")
    return value


def _stats(rows):
    # Completion order depends on the workers. Merge intervals by start time.
    times = sorted((r["start_s"], r["wall_s"]) for r in rows)
    end = active = 0.0
    for start, wall in times:
        stop = _seconds(start + wall)
        active += max(0.0, stop - max(start, end))
        end = max(end, stop)
    durations = [wall for _, wall in times]
    return {
        "calls": len(rows),
        "min_s": min(durations),
        "max_s": max(durations),
        "active_s": active,
        "span_s": end - times[0][0],
        "errors": sum(r.get("rc") not in (None, 0) for r in rows),
        "timeouts": sum(r.get("timed_out") is True for r in rows),
        "unknown_rc": sum(
            r.get("rc", 0) is None and not r.get("timed_out") for r in rows
        ),
    }


def _stage(row):
    stage = row.get("stage")
    if stage == "python3":
        return "compile"
    if stage in ("ngspice", "xyce"):
        tag = row.get("phase")
        if tag in _SOLVES or tag == "model_probe":
            return tag
        if row.get("corner") in ("tt", "ss", "ff"):
            return "pvt"
        return "spice_other"
    if stage in _LABELS and stage not in ("physical", "spice"):
        return stage
    return "other"


def _summarize(header, rows, grade, result):
    engine = header.get("engine")
    if engine not in ("ngspice", "xyce"):
        raise ValueError("unknown solver")
    elapsed = None
    passed = None
    if grade is not None:
        elapsed = _seconds(grade["wall_s"])
        if type(grade.get("passed")) is not bool:
            raise ValueError("invalid grade")
        if result is not None:
            if result.get("passed") is not grade["passed"]:
                raise ValueError("inconsistent verdict")
            passed = grade["passed"]
    groups = defaultdict(list)
    tools = []
    hits = 0
    plugin_unused = False
    for row in rows:
        if row.get("stage") in ("start", "grade", None):
            raise ValueError("mixed timing records")
        if row["stage"] == "plugin_unused":
            plugin_unused = True
            continue
        end = _seconds(row["start_s"]) + _seconds(row["wall_s"])
        # Native receipts round durations to ms and grades to centiseconds.
        if elapsed is not None and end > elapsed + 0.01:
            raise ValueError("event outside grade")
        key = _stage(row)
        if (key in _TOOLS or key == "simulation") and (
            "rc" not in row or (row["rc"] is not None and type(row["rc"]) is not int)
        ):
            raise ValueError("invalid return code")
        if row.get("timed_out") is True and row.get("rc") is not None:
            raise ValueError("conflicting time-out and return code")
        if row["stage"] in ("ngspice", "xyce") and row["stage"] != engine:
            raise ValueError("mixed solver records")
        groups[key].append(row)
        if key in _PHYSICAL:
            groups["physical"].append(row)
        if key in _SOLVES or key == "model_probe":
            groups["spice"].append(row)
        if key in _TOOLS:
            tools.append(row)
        hits += row.get("cache") == "hit"
    stages = {key: _stats(groups[key]) for key in _LABELS if key in groups}
    if any(s["timeouts"] for s in stages.values()):
        status = "timeout"
    elif plugin_unused or any(s["errors"] or s["unknown_rc"] for s in stages.values()):
        status = "error"
    elif passed is None or (passed and not tools and not hits):
        status = "incomplete"
    else:
        status = "passed" if passed else "failed"
    return {
        "schema": 1,
        "engine": engine,
        "status": status,
        "passed": passed,
        "grade_wall_s": elapsed,
        "cache_hits": hits,
        "stages": stages,
        "tool_active_s": _stats(tools)["active_s"] if tools else 0.0,
        "bottleneck": max(
            (key for key in _TOOLS if key in stages),
            key=lambda key: stages[key]["active_s"],
            default=None,
        ),
    }


def summarize(directory: Path) -> dict:
    """Read a single VoltRoll or native timing harness run, including partial runs."""
    directory = Path(directory)
    with (directory / "timings.jsonl").open() as stream:
        header = json.loads(stream.readline())
        if header.get("stage") not in ("start", None):
            raise ValueError("missing start record")
        rows = [json.loads(line) for line in stream]
    grade = rows.pop() if rows and rows[-1].get("stage") == "grade" else None
    path = directory / "result.json"
    result = json.loads(path.read_text()) if path.exists() else None
    return _summarize(header, rows, grade, result)


def summarize_archive(path: Path, case: str) -> dict:
    """Read one named case in a consolidated native timing archive."""
    record = json.loads(Path(path).read_text())[case]
    grade = {"wall_s": record["grade_s"], "passed": record["passed"]}
    report = _summarize(record, record["calls"], grade, record)
    if "container_s" in record:
        report["container_s"] = _seconds(record["container_s"])
    return report


def markdown(report: dict) -> str:
    elapsed = report["grade_wall_s"]
    duration = "unavailable" if elapsed is None else f"{elapsed:.3f} s"
    verdict = {True: "pass", False: "fail", None: "missing"}[report["passed"]]
    lines = [
        "# Verification timing",
        "",
        (
            f"**{report['engine']}** · Run {report['status']} · Grader verdict {verdict}"
            f" · Grade wall time {duration} · {report['cache_hits']} cache hits"
        ),
        "",
    ]
    if "container_s" in report:
        lines.extend([f"Container wall time {report['container_s']:.3f} s", ""])
    if report["bottleneck"]:
        name = _LABELS[report["bottleneck"]]
        lines.extend(
            [f"**{name}** had the longest active time among individual stages.", ""]
        )
    lines.extend(
        [
            "| Stage | Calls | Min s | Max s | Active s | Span s | Nonzero | Timeouts | Unknown exit |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, s in report["stages"].items():
        lines.append(
            f"| {_LABELS[key]} | {s['calls']} | {s['min_s']:.3f} | {s['max_s']:.3f}"
            f" | {s['active_s']:.3f} | {s['span_s']:.3f} | {s['errors']}"
            f" | {s['timeouts']} | {s['unknown_rc']} |"
        )
    lines.extend(
        [
            "",
            (
                "Active time counts overlapping calls once. Span includes gaps from the first start "
                "to the last finish. Physical checks cover Magic, KLayout and Netgen. Solver totals "
                "include model probes. Rows overlap and cannot be added. Missing stages have no "
                "recorded calls. A missing exit code alone cannot confirm a timeout."
            ),
            "",
            (
                "Grade wall time excludes container startup and teardown. A grade or solver error "
                "can end a run early. Compare equivalent completed work before claiming a speedup."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="grade directory or native archive")
    parser.add_argument("--case", help="named case in a native timing archive")
    parser.add_argument(
        "-o", "--output", type=Path, help="new JSON file, defaults to stdout"
    )
    parser.add_argument("--markdown", type=Path, help="new Markdown file")
    args = parser.parse_args(argv)
    try:
        report = (
            summarize_archive(args.source, args.case)
            if args.case is not None
            else summarize(args.source)
        )
        data = json.dumps(report, indent=2, allow_nan=False)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
        parser.error("missing, malformed or inconsistent timing records")
    try:
        if args.output:
            with args.output.open("x") as stream:
                print(data, file=stream)
        else:
            print(data)
        if args.markdown:
            with args.markdown.open("x") as stream:
                stream.write(markdown(report))
    except OSError:
        parser.error("could not create report, use fresh output paths")


if __name__ == "__main__":
    main()
