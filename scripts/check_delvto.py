#!/usr/bin/env python3
"""Test a proposed BSIM4 mismatch shortcut on a synthetic SKY130A inverter."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from voltroll.bins import _INIT, _stage
from voltroll.cli import checked_values


def prepare(lib, corner, folder):
    # Use the full 1.8 V bins and original corner/calibration terms. Give each
    # wrapper in a private copy one extra argument for an additive threshold shift.
    _stage(
        lib, corner, {f"{k}short_model.{i}" for k in "np" for i in range(1, 49)}, folder
    )
    for kind in "np":
        path = folder / f"{kind}.spice"
        text, wrappers = re.subn(
            r"(?m)^(\.subckt .+)$", r"\1 vr_shift=0", path.read_text()
        )
        text, shifts = re.subn(
            r"(?m)^(\+ delvto = \{)(.+)\}$", r"\1(\2)+vr_shift}", text
        )
        if (wrappers, shifts) != (1, 1):
            raise ValueError("unknown model wrapper")
        path.write_text(text)
    (folder / ".spiceinit").write_text(_INIT)


def transient(folder, corner, temp, device, delta, mode):
    node = "gate" if mode == "source" else "in"
    source = f"Voffset in gate DC {delta}" if mode == "source" else ""
    n = node if device == "n" else "in"
    p = node if device == "p" else "in"
    shift = delta if mode == "threshold" else 0
    deck = f"""* SKY130A mismatch diagnostic
.lib "slim.lib" {corner}
.temp {temp}
.option klu method=gear reltol=1e-6 abstol=1e-15 vntol=1e-9
Vdd v 0 1.8
Vin in 0 PULSE(0 1.8 1n 1n 1n 2n 8n)
{source}
Xn y {n} 0 0 sky130_fd_pr__nfet_01v8 w=1 l=0.15 vr_shift={shift if device == "n" else 0}
Xp y {p} v v sky130_fd_pr__pfet_01v8 w=2 l=0.15 vr_shift={shift if device == "p" else 0}
Cload y 0 12f
.tran 0.5p 6n 0 0.5p
.meas tran fall when v(y)=0.9 fall=1
.meas tran rise when v(y)=0.9 rise=1
.meas tran down find v(y) at=1.65n
.meas tran up find v(y) at=4.65n
.end
"""
    (folder / "test.cir").write_text(deck)
    proc = subprocess.run(
        ["ngspice", "-b", "test.cir"],
        cwd=folder,
        text=True,
        timeout=90,
        check=True,
        capture_output=True,
        env=dict(
            os.environ,
            HOME=str(folder),
            OMP_THREAD_LIMIT="1",
            VOLTROLL_LINEAR="",
            NGSPICE_MEAS_PRECISION="15",
        ),
    )
    log = proc.stdout + "\n" + proc.stderr
    if "Using KLU as Direct Linear Solver" not in log or re.search(
        r"(?i)error:|aborted|timestep too small|unknown parameter", log
    ):
        raise ValueError("unexpected solver output")
    return checked_values(deck, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--corner", choices=["tt", "ss", "ff"], default="tt")
    args = parser.parse_args()
    temp = {"tt": 27, "ss": 125, "ff": -40}[args.corner]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        prepare(args.library.resolve(strict=True), args.corner, folder)
        for device in "np":
            for delta in (0, 0.025, -0.025):
                a, b = [
                    transient(folder, args.corner, temp, device, delta, m)
                    for m in ("source", "threshold")
                ]
                rows.append(
                    {
                        "device": device,
                        "offset_v": delta,
                        "source": a,
                        "threshold": b,
                        "max_delta_v": max(abs(a[k] - b[k]) for k in ("up", "down")),
                        "max_delta_s": max(abs(a[k] - b[k]) for k in ("rise", "fall")),
                    }
                )
    print(json.dumps({"corner": args.corner, "temp_c": temp, "runs": rows}, indent=2))


if __name__ == "__main__":
    main()
