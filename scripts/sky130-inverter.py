#!/usr/bin/env python3
"""Check the combined SKY130A library and an ngspice-47 KLU inverter transient.

Run with PDK_ROOT pointing to the directory containing sky130A. No grading inputs
are needed. With VOLTROLL_LINEAR set, require at least one accepted plugin solve.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

DIGEST = "48de7c677e2c6e7d09b2559279de9f818be71010a4aa933d728eb4db3b133c84"

CIRCUIT = """SKY130A TT CMOS inverter, 20 fF load
.lib "sky130A/libs.tech/combined/sky130.lib.spice" tt
.temp 27
.option klu method=gear reltol=2e-3 abstol=1e-12 vntol=1e-6
VDD vdd 0 1.8
Vin in 0 PULSE(0 1.8 1n 10p 10p 1n 2n)
X1 out in 0 0 sky130_fd_pr__nfet_01v8 L=0.15 W=1
X2 out in vdd vdd sky130_fd_pr__pfet_01v8 L=0.15 W=2
C1 out 0 20f
.tran 1p 4n
.meas tran high find v(out) at=0.7n
.meas tran low find v(out) at=1.7n
.end
"""


def main():
    root = Path(os.environ["PDK_ROOT"]).resolve() / "sky130A"
    model = root / "libs.tech/combined/sky130.lib.spice"
    if hashlib.sha256(model.read_bytes()).hexdigest() != DIGEST:
        raise SystemExit("Unexpected SKY130A combined deck SHA-256")
    exe = shutil.which("ngspice")
    if not exe:
        raise SystemExit("ngspice not on PATH")
    banner = subprocess.check_output(
        [exe, "--version"], stderr=subprocess.STDOUT, text=True
    )
    if "ngspice-47" not in banner or "KLU" not in banner:
        raise SystemExit("Expected ngspice-47 with KLU")
    with tempfile.TemporaryDirectory(prefix="voltroll-tt-") as tmp:
        work = Path(tmp)
        (work / "sky130A").symlink_to(root, target_is_directory=True)
        (work / ".spiceinit").write_text(
            "set ngbehavior=hsa\nset ng_nomodcheck\nset num_threads=1\n"
        )
        (work / "inv.cir").write_text(CIRCUIT)
        proc = subprocess.run(
            [str(Path(exe).absolute()), "-b", "inv.cir"],
            cwd=work,
            env=dict(
                os.environ, HOME=tmp, OMP_THREAD_LIMIT="1", NGSPICE_MEAS_PRECISION="15"
            ),
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
        )
    log = proc.stdout + "\n" + proc.stderr
    if (
        proc.returncode
        or "Using KLU as Direct Linear Solver" not in log
        or re.search(r"(?i)simulation aborted|timestep too small|error:", log)
    ):
        raise SystemExit(f"ngspice failed\n{log[-1600:]}")
    values = {}
    for name, lower, upper in (("high", 1.44, 1.85), ("low", -0.05, 0.36)):
        matches = re.findall(rf"(?m)^{name}\s*=\s*(\S+)\s*$", log)
        if len(matches) != 1 or not lower <= float(matches[0]) <= upper:
            raise SystemExit(f"Missing, duplicate or invalid {name} voltage")
        values[name] = float(matches[0])
    counters = re.findall(
        r"voltroll_linear accepted=(\d+) fallback=(\d+) rejected=(\d+)", log
    )
    if os.environ.get("VOLTROLL_LINEAR"):
        if len(counters) != 1 or int(counters[0][0]) == 0:
            raise SystemExit(
                "No accepted plugin solves. Inspect plugin configuration and matrix size."
            )
        values.update(zip(("accepted", "fallback", "rejected"), map(int, counters[0])))
    print(json.dumps(values, allow_nan=False))


if __name__ == "__main__":
    main()
