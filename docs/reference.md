# Two reproducible electrical checks

These examples need no MacroGen tasks. They test the simulator interface and a small transient. They cannot establish a rollout speedup or a full-macro verdict.

## Build ngspice 47

Use Linux with Git, GCC/G++, GNU Make, m4, Autoconf, Automake, Libtool, Bison, Flex and Python 3. From the project root, use empty installation directories and keep both builds separate.

```sh
JOBS=4 scripts/build-ngspice.sh stock
JOBS=4 scripts/build-ngspice.sh hook
export PATH="$PWD/build/ngspice-stock/bin:$PATH"
```

Each invocation checks out [ngspice-47](https://github.com/ngspice/ngspice/tree/a80f6e3e95d51534905b1f23410a951802666656), verifies its commit and builds a headless KLU/OpenMP executable. The second build applies [the optional plugin patch](../native/patch_ngspice.py). The source remains beside each installation. Programs and PDKs you fetch have their own licenses.

## Compare the 6T SRAM transient with Level 1 SPICE

Install NumPy. The reference runs CPU KLU with the plugin disabled, starting from specified capacitor voltages and no DC operating point. Use `deck(offsets)` to inspect the standalone circuit and `reference(offsets)` to run it. Each call returns 12 rows of four voltages in Q, QB, BL, BR order. Missing, duplicate and nonfinite measurements fail the check.

```sh
python3 -c 'from voltroll.reference import reference; print(reference([0.0]*6))'
```

The six offsets in volts apply to threshold **magnitude** in this order.

| Devices | W/L | KP (µA/V²) |
| --- | ---: | ---: |
| Q pull-down, Q pull-up | 2, 1 | 200, 100 |
| QB pull-down, QB pull-up | 2, 1 | 200, 100 |
| Q to BL, QB to BR | 1.5, 1.5 | 200, 200 |

For each transistor, VTO is ±(0.45 V + offset), positive for NMOS and negative for PMOS at zero offset. Explicit storage capacitors are 5 fF each, with 40 fF on each bit line. A 500 Ω resistor couples each line to its driver. For a 1.8 V supply, run `0r-h1r-h0r1r` in consecutive 1 ns cycles. Digits write Q, `r` reads, `-` idles and `h` holds the word line low while the BL driver goes low. A sample occurs 650 ps into each cycle. The 0.5 ps maximum SPICE step and tighter tolerances provide a comparison for fixed-step numerical integration. In the first nominal read, Q rose to 0.338374 V and BL fell to 1.719007 V. The simplified device model omits foundry parasitic and mismatch physics. Use the full PDK and reference grader for verification.

## Check the sparse solver hook with real SKY130A models

If you already have the matching PDK, set `PDK_ROOT` to the directory containing `sky130A`. Otherwise fetch just the common and primitive-device bundles with curl, GNU tar, zstd and sha256sum. The [Ciel release](https://github.com/fossi-foundation/ciel-releases/releases/tag/sky130-1689ac3f2dc763876eaf967227c7dfe831b031ae) is pinned by revision and both archive digests.

```sh
scripts/fetch-sky130.sh build/test-pdks
export PDK_ROOT="$PWD/build/test-pdks"
unset VOLTROLL_LINEAR
python3 scripts/sky130-inverter.py

make -C native test
PATH="$PWD/build/ngspice-hook/bin:$PATH" \
    VOLTROLL_LINEAR="$PWD/native/build/test_backend.so" \
    python3 scripts/sky130-inverter.py
```

The inverter uses the combined TT deck at 27 °C with a 20 fF load. Check the output at 0.7 and 1.7 ns. With a plugin selected, the script requires at least one accepted solve. The included test backend uses a small CPU dense LU for validating the interface. It handles at most 32 equations.

| Local smoke check | High (V) | Low (V) | Accepted plugin solves |
| --- | ---: | ---: | ---: |
| Stock ngspice 47 KLU | 1.79999999647 | 3.45937269 × 10⁻⁷ | — |
| Patched ngspice 47 with CPU test backend | 1.79999999647 | 3.45937269 × 10⁻⁷ | 8,058 |

Both sampled values agreed within 4 × 10⁻¹⁵ V in this run. The plugin reported zero fallbacks and zero rejected solves. A GPU run requires a separate CUDA backend and device. A two-transistor circuit is useful for detecting wiring and model-loading mistakes. Evaluate latency on representative extracted macros.
