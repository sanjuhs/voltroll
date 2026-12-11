# Digital toolchain smoke test

[Run the synthetic flow](../scripts/smoke_digital.py) to check whether Yosys, ABC and OpenROAD can synthesize, place and route a small SKY130 HD circuit. Two 4-bit input registers feed a bitwise XOR and a 4-bit output register. The design is independent of any benchmark submission.

## Run

Use Python 3.10+, Yosys with `yosys-abc`, OpenROAD and the SKY130A high-density standard cell library. The primitive-only PDK fetch script omits the standard cells. With a complete PDK, run from this project's source root, using a fresh output path.

```sh
python3 scripts/smoke_digital.py --pdk "$PDK_ROOT/sky130A" --out runs/digital --threads 2
```

To fetch only the three required files for this test on Linux, use curl, GNU tar and zstd. This example checks the hash of the public Ciel release prior to extracting the specific files into a temporary directory.

```sh
set -eu
PDK_ROOT=$(mktemp -d)
rev=1689ac3f2dc763876eaf967227c7dfe831b031ae
url=https://github.com/fossi-foundation/ciel-releases/releases/download/sky130-$rev
(
  cd "$PDK_ROOT"
  curl --fail --location --retry 2 "$url/sky130_fd_sc_hd.tar.zst" -o hd.tar.zst
  echo '388d5aacc5dd70b2b79fd12507209cda9eea02edac65321841f0c161b34620ee  hd.tar.zst' | sha256sum --check
  lib=sky130A/libs.ref/sky130_fd_sc_hd
  tar --zstd --no-same-owner -xf hd.tar.zst \
    "$lib/techlef/sky130_fd_sc_hd__nom.tlef" \
    "$lib/lef/sky130_fd_sc_hd.lef" \
    "$lib/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
)
python3 scripts/smoke_digital.py --pdk "$PDK_ROOT/sky130A" --out "$PDK_ROOT/run"
```

## Interpret the result

The script verifies all four bit paths through the actual Yosys JSON graph, including the common clock and the order of input and output flip-flops. OpenROAD builds a power mesh, places pins and cells, checks legal placement, runs global and detailed routing and checks that the design is routed. It writes a DEF, reports a register timing path, and runs its own antenna checker.

A zero exit requires a validated mapping, 16 instances and 25 signal nets, empty final DRC report, explicit zero final router and antenna counts, a finite timing result and all stage markers. Unsupported mappings or report formats fail the smoke test. The output folder includes the input copies, RTL, tool scripts, logs, reports, mapped netlist, routed DEF and `summary.json`. Keep the input copies under their original licenses. The single JSON console record includes tool revisions, input hashes, subprocess wall times and OpenROAD stage durations. Stage durations are nested in the process time.

A local CPU test using Yosys 0.71 (`b4c586fd3`) and OpenROAD `26Q4-2518-g7b26270095` with two threads took 0.57 s for synthesis and 3.29 s for OpenROAD, including 2.37 s of detailed routing. The result contained 12 flip-flops, four XORs and 25 routed nets. Both tools came from the Linux amd64 layers of `hpretl/iic-osic-tools@sha256:bc8a36ad88a3c9a8edf24cb4fa97141aaa570e1243be50b28eb90f980498e380`. The OpenROAD banner reported `-GPU`. A separate one-thread check with compressed Liberty also succeeded. These observations measure a tiny toolchain check only.

**Coverage limits.** The router reported zero final violations, but warned that it skipped some LEF58 enclosure entries without a cut class (`DRT-0349`) and ignored an obsolete LEF extension statement (`ODB-0220`). The timing check uses a 10 ns ideal clock at TT, 25 °C and 1.8 V, without clock-tree synthesis or extracted wire parasitics. This design includes no custom macro. Retain the benchmark's macro checks, physical verification, extraction and electrical grading. OpenROAD's antenna checks and the separate [area-ratio screen](antenna.md) cannot replace Magic antenna verification.
