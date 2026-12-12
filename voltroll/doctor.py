"""Exercise the worker offline on small public circuits. This is a readiness check."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _run(root, *cmd, plugin=""):
    env = dict(
        os.environ,
        HOME=str(root),
        KLAYOUT_HOME=str(root),
        CUPY_CACHE_DIR=str(root / "cupy"),
        VOLTROLL_LINEAR=plugin,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        QT_QPA_PLATFORM="offscreen",
    )
    env.pop("DISPLAY", None)
    result = subprocess.run(
        cmd,
        check=False,
        cwd=root,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=90,
    )
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {result.stdout.strip()[-240:]}")
    return result.stdout


def _python(root, pdk):
    _run(
        root,
        sys.executable,
        "-c",
        "import gdspy, gymnasium, klayout.db, numpy, pydantic, scipy",
    )


def _magic(root, pdk):
    (root / "probe.tcl").write_text('puts "technology=[tech name]"\nquit -noprompt\n')
    rc = pdk / "libs.tech/magic/sky130A.magicrc"
    log = _run(root, "magic", "-dnull", "-noconsole", "-rcfile", rc, "probe.tcl")
    _require("technology=sky130A" in log, "could not load SKY130A technology")


def _netgen(root, pdk):
    for name in ("left", "right"):
        (root / f"{name}.sp").write_text(
            """* inverter
.subckt inv i y vp vn
M1 y i vp vp sky130_fd_pr__pfet_01v8 w=2 l=0.15
M2 y i vn vn sky130_fd_pr__nfet_01v8 w=1 l=0.15
.ends inv
"""
        )
    setup = pdk / "libs.tech/netgen/sky130A_setup.tcl"
    _require(setup.is_file(), "missing SKY130A LVS setup")
    _run(
        root, "netgen", "-batch", "lvs", "left.sp inv", "right.sp inv", setup, "lvs.log"
    )
    _require(
        "Circuits match uniquely" in (root / "lvs.log").read_text(),
        "inverter LVS failed",
    )


def _klayout(root, pdk):
    _require(
        (pdk / "libs.tech/klayout/drc/sky130A_mr.drc").is_file(), "missing MR rule deck"
    )
    (root / "probe.rb").write_text(
        """include RBA
l = Layout.new
l.create_cell("TEST").shapes(l.layer(68,20)).insert(Box.new(0,0,10000,10000))
l.write("probe.gds")
"""
    )
    _run(root, "klayout", "-b", "-r", "probe.rb")
    _require((root / "probe.gds").stat().st_size > 0, "empty GDS")


def _xyce(root, pdk):
    (root / "divider.cir").write_text(
        """DC divider
V1 in 0 1
R1 in y 1k
R2 y 0 1k
.tran 1n 2n
.measure tran vhalf find v(y) at=1n
.end
"""
    )
    _run(root, "Xyce", "divider.cir")
    output = (root / "divider.cir.mt0").read_text()
    m = re.search(r"(?im)^vhalf\s*=\s*(\S+)", output)
    _require(m and float(m[1]) == 0.5, "wrong divider voltage")


def _yosys(root, pdk):
    (root / "probe.v").write_text(
        "module probe(input a,b, output y); assign y=a&b; endmodule\n"
    )
    _run(
        root,
        "yosys",
        "-q",
        "-p",
        "read_verilog probe.v; synth -top probe; write_json out.json",
    )
    cells = json.loads((root / "out.json").read_text())["modules"]["probe"]["cells"]
    _require(bool(cells), "empty synthesis result")


def _openroad(root, pdk):
    hd = pdk / "libs.ref/sky130_fd_sc_hd"
    lib = hd / "lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
    if not lib.exists():
        lib = lib.with_suffix(".lib.gz")
    (root / "probe.tcl").write_text(
        f"""read_lef {{{hd}/techlef/sky130_fd_sc_hd__nom.tlef}}
read_lef {{{hd}/lef/sky130_fd_sc_hd.lef}}
read_liberty {{{lib}}}
puts "lib_cells=[llength [get_lib_cells *]]"
"""
    )
    log = _run(root, "openroad", "-no_init", "-exit", "probe.tcl")
    m = re.search(r"lib_cells=(\d+)", log)
    _require(m and int(m[1]) > 0, "missing SKY130 HD cells")
    return {"lib_cells": int(m[1])}


def _inverter(root, pdk, plugin=""):
    (root / ".spiceinit").write_text(
        "set ngbehavior=hsa\nset ng_nomodcheck\nset num_threads=1\n"
    )
    (root / "inv.sp").write_text(
        f"""SKY130A TT loaded inverter
.lib "{pdk}/libs.tech/combined/sky130.lib.spice" tt
.option klu method=gear
Vdd vdd 0 1.8
Vin in 0 pulse(0 1.8 1n 0.1n 0.1n 3n 7n)
Xn y in 0 0 sky130_fd_pr__nfet_01v8 w=1 l=0.15
Xp y in vdd vdd sky130_fd_pr__pfet_01v8 w=2 l=0.15
R1 y out 120
C1 out 0 16f
.tran 0.05n 7n
.meas tran low_v find v(out) at=3n
.meas tran high_v find v(out) at=6n
.meas tran delay_s trig v(in) val=0.9 rise=1 targ v(out) val=0.9 fall=1
.end
"""
    )
    log = _run(root, "ngspice", "-b", "inv.sp", plugin=plugin)
    _require(
        "Using KLU" in log and "aborted" not in log.lower(), "KLU transient failed"
    )
    measures = re.findall(r"(?m)^\s*(low_v|high_v|delay_s)\s*=\s*(\S+)", log)
    values = {name: float(value) for name, value in measures}
    _require(
        len(measures) == len(values) == 3
        and abs(values["low_v"]) < 0.3
        and abs(values["high_v"] - 1.8) < 0.3
        and 0 < values["delay_s"] < 2e-9,
        "inverter measurements failed",
    )
    if plugin:
        stats = re.findall(
            r"voltroll_linear accepted=(\d+) fallback=(\d+) rejected=(\d+)", log
        )
        _require(len(stats) == 1, "missing solve counters, check hooked ngspice")
        accepted, fallback, rejected = map(int, stats[0])
        _require(
            accepted and not fallback and not rejected,
            f"unexpected cuDSS counts {stats[0]}",
        )
        values["accepted"] = accepted
    return values


def _cuda(root, pdk):
    result = _run(
        root,
        sys.executable,
        "-c",
        """import cupy as cp
import json
kernel = cp.RawKernel('extern "C" __global__ void test(double* x){x[0] *= 2.;}', 'test')
x = cp.array([1.25], dtype=cp.float64)
kernel((1,), (1,), (x,))
if x.get()[0] != 2.5:
    raise RuntimeError("wrong CUDA kernel result")
print(json.dumps(cp.cuda.runtime.getDeviceProperties(0)["name"].decode()))
""",
    )
    return {"device": json.loads(result.splitlines()[-1])}


def _probe(fn, pdk):
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            result = {"ok": True, **(fn(Path(tmp), pdk) or {})}
    except (
        LookupError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {**result, "wall_s": round(time.monotonic() - start, 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", action="store_true", help="also require CUDA and cuDSS solves"
    )
    args = parser.parse_args(argv)
    pdk = Path(
        os.environ.get("PDK_ROOT", "/foss/pdks"), os.environ.get("PDK", "sky130A")
    ).resolve()
    start = time.monotonic()
    probes = {
        "ngspice": _inverter,
        "klayout": _klayout,
        "magic": _magic,
        "netgen": _netgen,
        "xyce": _xyce,
        "yosys": _yosys,
        "openroad": _openroad,
        "python": _python,
    }
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {k: pool.submit(_probe, fn, pdk) for k, fn in probes.items()}
        checks = {k: job.result() for k, job in jobs.items()}

    if args.gpu:

        def cudss(root, pdk):
            _require(
                checks["ngspice"]["ok"] and checks["cuda"]["ok"],
                "requires CUDA and KLU",
            )
            values = _inverter(root, pdk, "/opt/voltroll/libvoltroll_cudss.so")
            for name in ("low_v", "high_v", "delay_s"):
                atol = 1e-15 if name == "delay_s" else 1e-6
                _require(
                    math.isclose(
                        values[name],
                        checks["ngspice"][name],
                        abs_tol=atol,
                        rel_tol=1e-4,
                    ),
                    f"KLU mismatch for {name}",
                )
            return values

        checks["cuda"] = _probe(_cuda, pdk)
        checks["cudss"] = _probe(cudss, pdk)
    ok = all(c["ok"] for c in checks.values())
    print(
        json.dumps(
            {
                "ok": ok,
                "gpu_requested": args.gpu,
                "checks": checks,
                "wall_s": round(time.monotonic() - start, 3),
            },
            allow_nan=False,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
