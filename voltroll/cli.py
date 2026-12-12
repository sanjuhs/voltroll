"""Trusted replay adapter. Import the private grader only inside one fresh process."""

import argparse
import json
import math
import os
import re
import subprocess
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from .cache import Cache, deck_key, digest, physical_key, slots, write_json
from .pivot import with_pivot
from .timeline import phase
from .xyce import expected_names, measurements, normalize_temperature

# A solver may emit measurements before aborting a later step. Xyce also
# reports counts of recovered step failures on successful runs.
_SOLVER_ABORT = re.compile(
    r"\b(?:simulation(?:\(s\))?\s+aborted|time\s*step\s+too\s+small|fatal\s+error|"
    r"transient\s+failure\s+(?:history|information))\b|^\s*(?:error|fatal)\s*:",
    re.IGNORECASE | re.MULTILINE,
)


def checked_values(text, output):
    expected = expected_names(text)
    found = {}
    for line in output.splitlines():
        m = re.match(r"^\s*(\w+)\s*=\s*(\S+)", line)
        if not m or m[1].lower() not in expected:
            continue
        name = m[1].lower()
        number = float(m[2])
        if name in found or not math.isfinite(number) or "failed" in line.lower():
            raise ValueError("unusable measurement")
        found[name] = number
    if found.keys() != expected:
        raise ValueError("incomplete measurement set")
    return found


def limits():
    cpu = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        cpu = min(cpu, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    mem_gib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1 << 30)
    try:
        mem_gib = min(
            mem_gib, int(Path("/sys/fs/cgroup/memory.max").read_text()) / (1 << 30)
        )
    except (OSError, ValueError):
        pass
    return cpu, mem_gib


def positive(s):
    n = int(s)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive count")
    return n


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    cmd = root.add_subparsers(required=True)
    g = cmd.add_parser(
        "grade", help="run a trusted archived submission in a private worker"
    )
    g.set_defaults(fn=grade)
    g.add_argument("--task-id", required=True)
    g.add_argument("--submission-dir", required=True, type=Path)
    g.add_argument(
        "--work-dir", required=True, type=Path, help="fresh private directory"
    )
    g.add_argument(
        "--slots", type=positive, help="concurrent solver processes per slot directory"
    )
    g.add_argument("--slot-dir", type=Path)
    g.add_argument("--engine", choices=["ngspice", "xyce"], default="ngspice")
    g.add_argument(
        "--threads", type=positive, default=1, help="threads per ngspice process"
    )
    g.add_argument(
        "--plugin",
        type=Path,
        help="absolute path to trusted experimental linear backend",
    )
    g.add_argument(
        "--speculative-mc", action="store_true", help="overlap SRAM PVT and MC"
    )
    g.add_argument(
        "--cache", type=Path, help="trusted deterministic worker replay only"
    )
    g.add_argument(
        "--runtime-id",
        help="64 lowercase hex digits covering the immutable worker environment",
    )
    g.add_argument(
        "--chunk-size",
        type=positive,
        help="experimental ROM/ADC replay, resets history",
    )
    g.add_argument(
        "--model-bins",
        action="store_true",
        help="experimental ngspice specialization of eligible V3 PEX decks",
    )
    g.add_argument(
        "--klu-pivot",
        action="store_true",
        help="experimental PIVREL=0.1 for eligible ngspice transients",
    )
    return root


class Replay:
    def __init__(self, v3, args, stream):
        self.v3 = v3
        self.args = args
        self.physical = v3._run_basic_physical_checks
        self.simulate = v3._run_ngspice
        self.run = subprocess.run
        self.lock = threading.Lock()
        self.stream = stream
        self.start = time.monotonic()
        self.totals = {
            "accepted": 0,
            "fallback": 0,
            "rejected": 0,
            "pivot_applied": 0,
            "pivot_bypassed": 0,
            "model_bins_selected": 0,
            "model_bins_bypassed": 0,
        }
        self.config = {
            "engine": args.engine,
            "klu_pivot": args.klu_pivot,
            "model_bins": args.model_bins,
            "threads": args.threads,
            "slots": args.slots,
            "chunk_size": args.chunk_size,
            "speculative_mc": args.speculative_mc,
            "plugin_sha256": digest(args.plugin.read_bytes()) if args.plugin else None,
            "grader_sha256": digest(Path(v3.__file__).read_bytes()),
        }
        self.cache = (
            Cache(args.cache, args.runtime_id, self.config) if args.cache else None
        )
        self.log("start", **self.config)

    def log(self, stage, start=None, **fields):
        if start is not None:
            fields.update(start_s=start - self.start, wall_s=time.monotonic() - start)
        with self.lock:
            print(json.dumps(dict(stage=stage, **fields)), file=self.stream, flush=True)

    def timed_run(self, cmd, *pos, **kw):
        stage = Path(cmd[0]).name.lower()
        if stage == "magic":
            stage += "_" + Path(kw.get("cwd", ".")).name
        if stage not in {
            "magic_drc",
            "magic_ant",
            "magic_lvs",
            "magic_pex",
            "python3",
            "klayout",
            "netgen",
            "ngspice",
            "xyce",
            "yosys",
            "openroad",
        }:
            stage = "other"
        tags = {}
        if stage in {"ngspice", "xyce"}:
            tags["phase"] = phase(Path(kw.get("cwd") or "."))
        rc = None
        start = time.monotonic()
        try:
            proc = self.run(cmd, *pos, **kw)
            rc = proc.returncode
            return proc
        except subprocess.TimeoutExpired:
            tags["timed_out"] = True
            raise
        except subprocess.CalledProcessError as exc:
            rc = exc.returncode
            raise
        finally:
            self.log(stage, start, rc=rc, **tags)

    def run_physical(
        self, gds_path, sp_path, top_cell, required_ports, work_dir, timeout_s=180
    ):
        start = time.monotonic()

        def compute():
            report = self.physical(
                gds_path, sp_path, top_cell, required_ports, work_dir, timeout_s
            )
            location = report.get("pex_path")
            return {
                "result": dict(report, pex_path=None),
                "pex": Path(location).read_text() if location else None,
                "name": Path(location).name if location else None,
            }

        def valid(obj):
            r = obj["result"]
            return (
                bool(obj["pex"])
                and r["drc_clean"] is True
                and r["lvs_clean"] is True
                and r["antenna_violations"] == 0
                and not r["antenna_error"]
                and not r["pex_error"]
                and r["pex_ports"]
                and obj["name"] == top_cell + "_rc_pex.spice"
                and Path(obj["name"]).name == obj["name"]
            )

        key = physical_key(gds_path, sp_path, top_cell, required_ports, timeout_s)
        obj, status = self.cache.run("physical", key, compute, valid)
        result = obj["result"]
        if obj["pex"] is not None:
            path = (work_dir / "pex" / obj["name"]).resolve()
            if status == "hit":
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x") as stream:
                    stream.write(obj["pex"])
            result["pex_path"] = str(path)
        self.log("physical_replay", start, cache=status)
        return result

    def run_solver(self, tb_path, work_dir, timeout_s):
        start = time.monotonic()
        text = tb_path.read_text()
        xyce = self.args.engine == "xyce"
        if xyce:
            text = normalize_temperature(text)
            tb_path.write_text(text)
        dc = bool(re.search(r"(?im)^\.dc\s", text))

        def compute():
            before = time.monotonic()
            with slots(self.args.slot_dir, self.args.slots):
                self.log("queue", before)
                if self.args.model_bins and not dc:
                    from .specialize import specialize

                    stage_start = time.monotonic()
                    try:
                        slim = specialize(text, work_dir / "models")
                    except (ValueError, OSError, subprocess.SubprocessError):
                        selected = False
                    else:
                        (work_dir / "original.cir").write_text(text)
                        tb_path.write_text(slim)
                        selected = True
                    with self.lock:
                        key = (
                            "model_bins_selected" if selected else "model_bins_bypassed"
                        )
                        self.totals[key] += 1
                    self.log("model_bins", stage_start, selected=selected)
                if self.args.klu_pivot and not dc:
                    before_pivot = tb_path.read_text()
                    stage_start = time.monotonic()
                    try:
                        modified = with_pivot(before_pivot)
                    except ValueError:
                        applied = False
                    else:
                        with (work_dir / "before-pivot.cir").open("x") as saved:
                            saved.write(before_pivot)
                        tb_path.write_text(modified)
                        applied = True
                    with self.lock:
                        key = "pivot_applied" if applied else "pivot_bypassed"
                        self.totals[key] += 1
                    self.log("klu_pivot", stage_start, applied=applied)
                rc, output = self.simulate(tb_path, work_dir, timeout_s)
            # Preserve raw data only in the private run. Never write it to the shared trace.
            (work_dir / "solver.log").write_text(output)
            stats = re.findall(
                r"voltroll_linear accepted=(\d+) fallback=(\d+) rejected=(\d+)", output
            )
            for row in stats:
                with self.lock:
                    for key, count in zip(("accepted", "fallback", "rejected"), row):
                        self.totals[key] += int(count)
            if rc:
                return {"rc": rc, "out": output}
            if _SOLVER_ABORT.search(output):
                return {"rc": -5, "out": "aborted simulation or solver error"}
            if xyce and (
                "Unrecognized dot line" in output
                or "End of Xyce(TM) Simulation" not in output
            ):
                return {"rc": -3, "out": "ignored directive or incomplete Xyce run"}
            if dc:
                return {"rc": rc, "out": output}
            try:
                vals = checked_values(text, output)
                if xyce:
                    mt = Path(str(tb_path) + ".mt0").read_text()
                    if measurements(mt, set(vals)) != vals:
                        raise ValueError("inconsistent Xyce measures")
                parsed = self.v3._parse_measures(output)
                if any(parsed.get(k) != v for k, v in vals.items()):
                    raise ValueError("measurement not understood by grader")
            except (ValueError, OSError):
                return {"rc": -4, "out": "invalid or incomplete measurements"}
            return {"rc": 0, "values": vals}

        def valid(data):
            if data["rc"] != 0:
                return False
            vals = data["values"]
            return vals.keys() == expected_names(text) and all(
                math.isfinite(v) for v in vals.values()
            )

        if self.cache and not dc:
            data, status = self.cache.run(
                "transient-v2", deck_key(text, timeout_s), compute, valid
            )
        else:
            data, status = compute(), "off"
        self.log("simulation", start, cache=status, rc=data["rc"], dc=dc)
        if "values" in data:
            write_json(work_dir / "values.json", data["values"])
            # The grader parses finite named measures. Do not recycle raw paths or diagnostics.
            return 0, "\n".join(f"{k} = {v:.17e}" for k, v in data["values"].items())
        return data["rc"], data["out"]

    def execute(self):
        with ExitStack() as scope:
            scope.enter_context(patch.object(subprocess, "run", self.timed_run))
            scope.enter_context(patch.object(self.v3, "_run_ngspice", self.run_solver))
            if self.cache:
                scope.enter_context(
                    patch.object(
                        self.v3, "_run_basic_physical_checks", self.run_physical
                    )
                )
            result = self.v3.grade_true_v3_submission(
                self.args.task_id, self.args.submission_dir, self.args.work_dir
            )
        if type(result.get("passed")) is not bool:
            raise ValueError("invalid verdict")
        if self.args.plugin and self.totals["accepted"] == 0:
            self.log("plugin_unused", self.start, **self.totals)
            raise RuntimeError(
                "no plugin solve accepted; check patch, device and solver.log"
            )
        self.log("grade", self.start, passed=result["passed"], **self.totals)
        return result


def grade(args):
    if not args.submission_dir.is_dir():
        raise ValueError("submission directory missing")
    if os.environ.get("TRUE_V3_SKIP_EXTRESIST", "0") != "0":
        raise ValueError("resistance extraction is required")
    if args.plugin and (not args.plugin.is_absolute() or not args.plugin.is_file()):
        raise ValueError("pass an absolute path to the built plugin")
    if args.plugin and args.cache:
        raise ValueError("plugin experiments require fresh measurements")
    if args.model_bins and (args.cache or args.engine != "ngspice"):
        raise ValueError("model bins require a fresh ngspice replay")
    if args.klu_pivot and (args.cache or args.engine != "ngspice"):
        raise ValueError("KLU pivot experiments require a fresh ngspice replay")
    if args.threads > 96 or (args.engine == "xyce" and args.threads != 1):
        raise ValueError("use 1..96 ngspice threads or one Xyce rank")
    cpu, gib = limits()
    if not args.slots:
        args.slots = (
            1 if args.plugin else max(1, min(cpu // args.threads, int((gib - 3) / 2.5)))
        )
    args.work_dir = args.work_dir.resolve()
    args.slot_dir = args.slot_dir or args.work_dir / ".slots"
    env = {
        "TRUE_V3_SPICE_ENGINE": args.engine,
        "TRUE_V3_PARALLEL": "1",
        "TRUE_V3_SKIP_EXTRESIST": "0",
        "TRUE_V3_XYCE_NP": "1",
        "TRUE_V3_XYCE_METHOD": "gear",
        "TRUE_V3_XYCE_LINSOL": "klu",
        "TRUE_V3_XYCE_NONLIN_RELTOL": "",
        "TRUE_V3_SPECULATIVE_MC": str(int(args.speculative_mc)),
        "TRUE_V3_NGSPICE_THREADS": str(args.threads),
        "TRUE_V3_CHUNK_SIZE": str(args.chunk_size or 0),
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VOLTROLL_LINEAR": str(args.plugin or ""),
    }
    with patch.dict(os.environ, env):
        from grader import true_v3

        args.work_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
        with (
            (args.work_dir / "timings.jsonl").open("x") as log,
            patch.object(true_v3, "SPICE_ENGINE", args.engine),
        ):
            runner = Replay(true_v3, args, log)
            result = runner.execute()
        result["voltroll"] = dict(
            runner.config,
            cache_enabled=bool(args.cache),
            **runner.totals,
            experimental=bool(
                args.chunk_size
                or args.plugin
                or args.cache
                or args.model_bins
                or args.klu_pivot
                or args.engine == "xyce"
            ),
        )
        write_json(args.work_dir / "result.json", result)
        print(json.dumps({"passed": result["passed"], **result["voltroll"]}))
    return 0


def main(argv=None):
    os.umask(0o077)
    args = parser().parse_args(argv)
    return args.fn(args)
