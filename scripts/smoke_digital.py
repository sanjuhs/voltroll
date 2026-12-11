"""Synthetic SKY130 HD synthesis, placement and signal-route smoke test."""

import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

RTL = """module smoke(input clk, input [3:0] a, b, output reg [3:0] q);
  reg [3:0] r, s;
  always @(posedge clk) begin
    r <= a;
    s <= b;
    q <= r ^ s;
  end
endmodule
"""
SYNTH = """read_verilog smoke.v
synth -top smoke -noabc
dfflibmap -liberty typical.lib
abc -liberty typical.lib
clean
stat -liberty typical.lib
write_json cells.json
write_verilog -noattr gates.v
"""
ROUTE = """set last [clock milliseconds]
proc mark {stage} {
  global last
  set now [clock milliseconds]
  puts "VOLTROLL $stage [expr {$now - $last}]"
  set last $now
}
read_lef tech.lef
read_lef cells.lef
read_liberty typical.lib
read_verilog gates.v
link_design smoke
create_clock -name sysclk -period 10 [get_ports clk]
initialize_floorplan -site unithd -die_area {0 0 100 100} -core_area {9.2 10.88 90.16 89.76}
make_tracks
add_global_connection -net VPWR -pin_pattern {^VP(WR|B)$} -power
add_global_connection -net VGND -pin_pattern {^V(GND|NB)$} -ground
global_connect
set_voltage_domain -name Core -power VPWR -ground VGND
define_pdn_grid -name mesh -voltage_domains {Core}
add_pdn_stripe -grid mesh -layer met1 -width 0.48 -followpins
add_pdn_stripe -grid mesh -layer met4 -width 2.0 -pitch 36 -offset 8
add_pdn_stripe -grid mesh -layer met5 -width 2.0 -pitch 36 -offset 8
add_pdn_connect -grid mesh -layers {met1 met4}
add_pdn_connect -grid mesh -layers {met4 met5}
pdngen
mark floorplan
place_pins -hor_layers met3 -ver_layers met2
global_placement -density 0.5
detailed_placement
check_placement -verbose
mark placement
set_routing_layers -signal met1-met5
global_route
mark global_route
detailed_route -output_drc route.drc
if {![design_is_routed -verbose]} {error "Incomplete routes"}
mark detailed_route
write_def routed.def
report_checks -path_delay max -format json > timing.json
check_antennas -report_file antenna.rpt
puts "VOLTROLL_COMPLETE"
"""


def validate_mapping(module):
    """Check the exact two-register-stage, bitwise-XOR graph."""
    ports = {name: port["bits"] for name, port in module["ports"].items()}
    flops, xors = {}, {}
    for cell in module["cells"].values():
        pins = cell["connections"]
        if any(len(v) != 1 for v in pins.values()):
            raise ValueError("expected scalar technology cells")
        if re.fullmatch(r"sky130_fd_sc_hd__dfxtp_\d+", cell["type"]):
            if pins["CLK"] != ports["clk"]:
                raise ValueError("flip-flop detached from clock")
            flops[pins["Q"][0]] = pins["D"][0]
        elif re.fullmatch(r"sky130_fd_sc_hd__xor2_\d+", cell["type"]):
            xors[pins["X"][0]] = (pins["A"][0], pins["B"][0])
        else:
            raise ValueError(f"unexpected mapping {cell['type']}")
    if len(flops) != 12 or len(xors) != 4 or len(module["cells"]) != 16:
        raise ValueError("expected 12 distinct DFF and four distinct XOR outputs")
    for i in range(4):
        drivers = xors[flops[ports["q"][i]]]
        if {flops[k] for k in drivers} != {ports["a"][i], ports["b"][i]}:
            raise ValueError("incorrect bit mapping")
    return {"dffs": len(flops), "xor2": len(xors)}


def check_route(out):
    text = (out / "pnr.log").read_text(errors="replace")
    if "VOLTROLL_COMPLETE" not in text:
        raise ValueError("missing route completion marker")
    if (out / "route.drc").read_bytes().strip():
        raise ValueError("router reported DRCs or an unrecognized output format")
    final = re.findall(r"Number of violations\s*=\s*(\d+)", text)
    if not final or int(final[-1]):
        raise ValueError("missing or nonzero final router violation count")
    for key in ("net", "pin"):
        if not re.search(rf"\[INFO ANT-\d+\] Found 0 {key} violations", text):
            raise ValueError(f"missing or nonzero antenna {key} count")
    layout = (out / "routed.def").read_text()
    for expr in (r"^COMPONENTS 16 ;", r"^NETS 25 ;", r"^END DESIGN"):
        if not re.search(expr, layout, re.MULTILINE):
            raise ValueError("incomplete or unexpected routed DEF")
    checks = json.loads((out / "timing.json").read_text())["checks"]
    if not checks or not all(
        c["path_group"] == "sysclk" and math.isfinite(c["slack"]) for c in checks
    ):
        raise ValueError("no valid timing results for sysclk")
    stages = {
        name: int(ms)
        for name, ms in re.findall(r"^VOLTROLL (\w+) (\d+)$", text, re.MULTILINE)
    }
    if set(stages) != {"floorplan", "placement", "global_route", "detailed_route"}:
        raise ValueError("missing stage timing")
    return {
        "router_violations": 0,
        "antenna_net_violations": 0,
        "antenna_pin_violations": 0,
        "routed_nets": 25,
        "ideal_clock_slack_ns": round(min(c["slack"] for c in checks) * 1e9, 4),
        "openroad_stages_ms": stages,
        "warning_codes": sorted(set(re.findall(r"\[WARNING ([A-Z]+-\d+)\]", text))),
    }


def run(out, cmd, log):
    start = time.perf_counter()
    with (out / log).open("xb") as stream:
        subprocess.run(
            cmd,
            cwd=out,
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
    return round(time.perf_counter() - start, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdk", type=Path, required=True, help="path to sky130A")
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    lib = args.pdk.resolve() / "libs.ref" / "sky130_fd_sc_hd"
    sources = {
        "tech.lef": lib / "techlef/sky130_fd_sc_hd__nom.tlef",
        "cells.lef": lib / "lef/sky130_fd_sc_hd.lef",
        "typical.lib": lib / "lib/sky130_fd_sc_hd__tt_025C_1v80.lib",
    }
    hashes = {}
    for name, path in sources.items():
        if name == "typical.lib" and not path.is_file():
            with gzip.open(str(path) + ".gz", "rb") as source:
                data = source.read()
        else:
            data = path.read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        # Fixed local names keep paths with spaces out of Yosys and Tcl.
        (out / name).write_bytes(data)
    (out / "smoke.v").write_text(RTL)
    (out / "map.ys").write_text(SYNTH)
    (out / "route.tcl").write_text(ROUTE)
    summary = {"input_sha256": hashes, "threads": args.threads}
    for tool, flag in (("yosys", "-V"), ("openroad", "-version")):
        exe = shutil.which(tool)
        if not exe:
            parser.error(f"{tool} not found on PATH")
        summary[tool] = subprocess.check_output(
            [exe, flag], text=True, timeout=15
        ).strip()
    summary["synthesis_s"] = run(out, ["yosys", "-s", "map.ys"], "synth.log")
    mapped = json.loads((out / "cells.json").read_text())["modules"]["smoke"]
    summary.update(validate_mapping(mapped))
    summary["openroad_s"] = run(
        out,
        ["openroad", "-no_init", "-threads", str(args.threads), "-exit", "route.tcl"],
        "pnr.log",
    )
    summary.update(check_route(out))
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
