"""Exercise real ngspice-47 transients without sharing benchmark inputs."""

import argparse
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

MEAS = re.compile(r"^\s*(vr_low|vr_high|vr_delay)\s*=\s*(\S+)", re.MULTILINE)
STATS = re.compile(r"voltroll_linear accepted=(\d+) fallback=(\d+) rejected=(\d+)")


def circuit(lib, corner, temp):
    devices = """.model nn nmos level=1 vto=0.41 kp=120u
.model pp pmos level=1 vto=-0.39 kp=55u
Mn y gn 0 0 nn w=1u l=0.15u
Mp y in vdd vdd pp w=2u l=0.15u"""
    if lib:
        devices = f""".lib "{lib}" {corner}
Xn y gn 0 0 sky130_fd_pr__nfet_01v8 w=1 l=0.15
Xp y in vdd vdd sky130_fd_pr__pfet_01v8 w=2 l=0.15"""
    return f"""VoltRoll inverter with a gate voltage offset and output RC
{devices}
.temp {temp}
.option klu method=gear reltol=2e-3 abstol=1e-12 vntol=1e-6
Vdd vdd 0 1.8
Vin in 0 pulse(0 1.8 1n 0.1n 0.1n 3n 7n)
Vtv3mis0 gn in 0.017
Rpar y out 120
Cload out 0 16f
.tran 0.01n 7n
.meas tran vr_low find v(out) at=3n
.meas tran vr_high find v(out) at=6n
.meas tran vr_delay trig v(in) val=0.9 rise=1 targ v(out) val=0.9 fall=1
.end
"""


def simulate(exe, deck, plugin=None, fault=None):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.pop("VOLTROLL_LINEAR", None)
    env.pop("VR_TEST_INJECT", None)
    if plugin:
        env["VOLTROLL_LINEAR"] = str(plugin)
    if fault:
        env["VR_TEST_INJECT"] = fault
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "inv.sp").write_text(deck)
        result = subprocess.run(
            [exe, "-n", "-b", "inv.sp"],
            cwd=tmp,
            env=env,
            text=True,
            capture_output=True,
            check=False,
            timeout=90,
        )
    log = result.stdout + result.stderr
    raw_measures = MEAS.findall(log)
    measures = {key: float(value) for key, value in raw_measures}
    stats = STATS.search(log)
    if (
        result.returncode
        or len(raw_measures) != 3
        or len(measures) != 3
        or any(not math.isfinite(v) for v in measures.values())
        or bool(plugin) != bool(stats)
        or measures["vr_low"] > 0.3
        or measures["vr_high"] < 1.5
        or measures["vr_delay"] <= 0
    ):
        raise RuntimeError(log[-4000:])
    return measures, tuple(map(int, stats.groups())) if stats else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ngspice")
    parser.add_argument("plugin", type=Path)
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="require plugin acceptance without CPU fault injection",
    )
    parser.add_argument("--stock", help="separate stock executable for reference")
    parser.add_argument("--sky130-lib", type=Path, default=os.getenv("VR_SKY130_LIB"))
    args = parser.parse_args()
    exe = str(Path(shutil.which(args.ngspice) or args.ngspice).resolve(strict=True))
    stock = args.stock or exe
    stock = str(Path(shutil.which(stock) or stock).resolve(strict=True))
    plugin = args.plugin.resolve(strict=True)
    lib = args.sky130_lib.resolve(strict=True) if args.sky130_lib else None
    for corner, temp in (
        [("tt", 27), ("ss", 125), ("ff", -40)] if lib else [("level1", 27)]
    ):
        deck = circuit(lib, corner, temp)
        reference, _ = simulate(stock, deck)
        if simulate(exe, deck)[0] != reference:
            raise RuntimeError("Disabled hook changed reference readings")
        print(f"{corner} KLU {reference}")
        for fault in (
            [None] if args.gpu else [None, "alternate", "wrong", "nan", "refuse"]
        ):
            values, stats = simulate(exe, deck, plugin, fault)
            accepted, fallback, rejected = stats
            if (
                (not fault and (not accepted or fallback))
                or (fault == "alternate" and (not accepted or not fallback or rejected))
                or (
                    fault in ("wrong", "nan")
                    and (accepted or not rejected or rejected != fallback)
                )
                or (fault == "refuse" and (accepted or not fallback or rejected))
            ):
                raise RuntimeError(f"Unexpected solver counts {stats} for {fault}")
            for label, value in values.items():
                tolerance = 1e-15 if label == "vr_delay" else 1e-6
                if not math.isclose(
                    reference[label], value, rel_tol=1e-4, abs_tol=tolerance
                ):
                    raise RuntimeError(
                        f"{label} mismatch {reference[label]} vs {value}"
                    )
            print(
                f"{corner} {fault or 'plugin'} accepted={accepted} fallback={fallback} rejected={rejected}"
            )


if __name__ == "__main__":
    main()
