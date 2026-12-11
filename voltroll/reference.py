"""Independent ngspice Level 1 cross-check for the educational 6T SRAM transient.

This is a prescribed circuit with fixed stimuli, independent of the SKY130 BSIM4
verification flow. The ngspice reference always uses CPU KLU, including when
running from a shell that has enabled the optional sparse solver plugin.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_PROGRAM = "0r-h1r-h0r1r"
_NODES = ("q", "qb", "bl", "br")


def _pwl(pin: str) -> str:
    points = []
    for cycle, op in enumerate(_PROGRAM):
        start = cycle * 1000  # integer ps keep PWL breakpoints exact
        if pin == "wl":
            active = 1.8 if op in "01r" else 0
            drive = [(0, 0), (100, 0), (150, active), (700, active), (750, 0)]
        else:
            low = (pin == "bl" and op in "0h") or (pin == "br" and op == "1")
            target = 0 if low else 1.8
            drive = [(0, 1.8), (50, target), (900, target), (950, 1.8)]
        points.extend(f"{start + offset}p {volts}" for offset, volts in drive)
    return "PWL(" + "\n+ ".join(points) + ")"


def deck(dv: list[float]) -> str:
    """Create a standalone deck, accepting six threshold-magnitude offsets in V."""
    offsets = np.asarray(dv, dtype=np.float64)
    if offsets.shape != (6,) or not np.isfinite(offsets).all():
        raise ValueError("expected six finite threshold offsets")
    lines = [
        "Level 1 6T SRAM, 12 cycles",
        ".option klu reltol=1e-7 abstol=1e-14 vntol=1e-9",
        ".temp 27",
        "Vdd vdd 0 1.8",
        "Vwl wl 0 " + _pwl("wl"),
        "Vl l 0 " + _pwl("bl"),
        "Vr r 0 " + _pwl("br"),
        "Rl l bl 500",
        "Rr r br 500",
        "Cq q 0 5f",
        "Cqb qb 0 5f",
        "Cl bl 0 40f",
        "Cr br 0 40f",
        ".ic v(q)=1.8 v(qb)=0 v(bl)=1.8 v(br)=1.8",
    ]
    devices = [
        ("q qb 0 0", "nmos", 2),
        ("q qb vdd vdd", "pmos", 1),
        ("qb q 0 0", "nmos", 2),
        ("qb q vdd vdd", "pmos", 1),
        ("q wl bl 0", "nmos", 1.5),
        ("qb wl br 0", "nmos", 1.5),
    ]
    for i, (pins, kind, width) in enumerate(devices):
        vto = (0.45 + offsets[i]) * (1 if kind == "nmos" else -1)
        kp = 200 if kind == "nmos" else 100
        lines.append(f"M{i} {pins} mod{i} W={width}u L=1u")
        lines.append(
            f".model mod{i} {kind}(level=1 vto={vto:.17g} kp={kp}u gamma=0 "
            "phi=0.6 lambda=0.04 tox=0 cgso=0 cgdo=0 cgbo=0 cj=0 cjsw=0)"
        )
    lines.append(".tran 0.5p 12n 0 0.5p uic")
    for cycle in range(len(_PROGRAM)):
        for n in _NODES:
            lines.append(f".meas tran v_{cycle}_{n} find v({n}) at={cycle}.65n")
    return "\n".join([*lines, ".end", ""])


def _samples(log: str) -> np.ndarray:
    if "Using KLU as Direct Linear Solver" not in log or re.search(
        r"(?i)simulation aborted|timestep too small|fatal error|error:", log
    ):
        raise RuntimeError(f"incomplete KLU simulation\n{log[-600:]}")
    values = {}
    for line in log.splitlines():
        if not line.lstrip().startswith("v_"):
            continue
        name, sep, text = line.partition("=")
        key = name.strip()
        if not sep or key in values:
            raise ValueError(f"ambiguous ngspice measure {key!r}")
        values[key] = float(text)
    expected = [f"v_{t}_{n}" for t in range(len(_PROGRAM)) for n in _NODES]
    if set(expected) != values.keys() or not np.isfinite(list(values.values())).all():
        raise ValueError("missing, unexpected or non-finite ngspice measures")
    return np.array([values[key] for key in expected]).reshape(len(_PROGRAM), 4)


def reference(dv: list[float], ngspice="ngspice") -> np.ndarray:
    """Return Q, QB, BL, BR in V at k + 0.65 ns, k=0..11. Requires ngspice 47 KLU."""
    circuit = deck(dv)
    exe = shutil.which(ngspice)
    if not exe:
        raise FileNotFoundError(f"ngspice executable {ngspice!r} unavailable")
    env = dict(os.environ, NGSPICE_MEAS_PRECISION="15", OMP_THREAD_LIMIT="1")
    env.pop("VOLTROLL_LINEAR", None)
    with tempfile.TemporaryDirectory(prefix="voltroll-reference-") as tmp:
        path = Path(tmp) / "cell.cir"
        path.write_text(circuit)
        result = subprocess.run(
            [str(Path(exe).absolute()), "-n", "-b", path.name],
            cwd=tmp,
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=True,
        )
        return _samples(result.stdout + "\n" + result.stderr)
