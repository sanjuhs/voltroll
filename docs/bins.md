# Specializing the SKY130A model library

A repeated transient may spend substantial CPU time reading model definitions and expanding device subcircuits. This experiment specializes the inputs to stock ngspice 47. It changes no BSIM4 equation, transistor geometry, timing constraint, convergence tolerance or stimulus. Only the observed device types and numbered model cards are retained in a separate library. The original PDK stays untouched.

## Local observations

A synthetic 6T array used 1.6 V, independent gate offsets with seed 42 and 60 ps of transient analysis. Each row is one pair of fresh, single-threaded ngspice processes on a shared CPU host, original first. Wall times include model loading, simulation, model reporting and writing all saved signals. Cache warmth, contention and disk effects were uncontrolled. This is an electrical fixture, separate from a functional SRAM submission.

| Array | FETs | Corner | Original | Staged | Ratio | Identical saved FP64 values |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 4 × 4 | 96 | TT, 27 °C | 6.954 s | 0.205 s | 34.0× | 45,765 |
| 4 × 4 | 96 | SS, 125 °C | 6.512 s | 0.237 s | 27.5× | 45,765 |
| 4 × 4 | 96 | FF, −40 °C | 5.873 s | 0.164 s | 35.8× | 45,765 |
| 26 × 16 | 2,496 | SS, 125 °C | 33.709 s | 7.893 s | 4.27× | 1,179,765 |

The full verification command pays **both** run times plus staging and comparison. Only a subsequent eligible run could benefit from the shorter time. Avoid extrapolating the ratios to long transients, physical checks or rollout latency. The 26 × 16 case included 14,565 saved vectors at 81 adaptive timesteps. Both wrappers selected bin 32 for this geometry. Other widths can select different bins.

## Reproduce the large pair

Run from the checkout on a trusted private worker with the [pinned PDK and stock ngspice](reference.md). Keep the output directory private. The command creates new files including the local PDK model material.

```sh
umask 077
mkdir -p runs
python3 scripts/mismatch_example.py runs/array.cir --rows 26 --cols 16 --seed 42 \
    --sky130 "$PDK_ROOT/sky130A/libs.tech/combined/sky130.lib.spice"
python3 -m voltroll.bins runs/array.cir --out runs/model-check
```

For the smaller case use 4 rows and 4 columns. To compare corners change both the library selector and the corresponding temperature in a new fixture. For each trial use a new output path.

1. Resolve one measured flat transient with explicit standard 1.8 V NFET and PFET wrappers and a quoted, absolute combined library path. Use trusted decks only. This process has normal user privileges.
2. Probe the original by asking ngspice for each instance's selected model. Refuse missing or ambiguous mappings. Preserve the corner switches and continuous parameter/global includes. Copy the wrappers with the union of observed model cards, in their original order.
3. Rerun the transient. Require the same model per device, finite matching measures, vector names and order, timestep grid, and every finite binary sample. The SHA-256 comparison starts at the raw plot name, after volatile metadata.
4. Look for `verified.json` and `verified.cir` together. On failure discard all staged material. Only the exact tested input in its original environment has evidence of equivalence. The staged library uses absolute references, so keep its files in place. Revalidate any change to circuit, geometry, corner, simulator, runtime or PDK.

The routine deliberately rejects includes, hierarchical decks, unsupported device types and extra analyses. It operates separately from the grader. Reuse on unseen inputs needs independent validation and an automatic stock fallback before any production integration.
## Extracted transient in one private worker

Use an absolute quoted `.include` of a single flattened PEX subcircuit, a matching combined `.lib`, a literal standard 1.8 V NFET/PFET geometry on each transistor, one `Xdut` and the V3 ngspice header. Use the original Gear, KLU and tolerance settings. MIMs, extra model types, explicit finger counts, unknown commands and ambiguous library or probe results are outside the supported dialect. Freeze the complete PDK and all transitive files. The selector checks hashes of the combined library and the wrapper files it copies.

```sh
umask 077
python -m voltroll.profile "$EXTRACTED_DECK" --out runs/extracted --pairs 2
```

The selector probes one device per distinct geometry with the original 48 bins for each used polarity. ngspice reports its choices. It retains the union of those cards in original order, with the wrapper, switch settings and corner parameter includes. All explicit voltage sources, including every independent mismatch source, remain in the circuit. Original and selected simulations run in alternating order, with one thread per fresh process. The script adds identical `.control` commands for the analysis, `rusage all` and writing all saved variables. It compares finite printed measures and hashes the entire binary plot starting at its plot name, including variables, time grid and samples. A discrepancy stops the run. The comparison scans the data in blocks. Allow about `8 × vectors × points` bytes on disk per plot plus headers and logs. Use `--timeout` to set a per-process diagnostic limit in seconds. It defaults to 900. This does not change the grader timeout.

Only a complete comparison writes both `verified.json` and `verified.cir`. Keep these and the supporting model files private, in place. Wall times include process startup and raw output. They exclude probe time, hashing, comparison and running the other arm. ngspice's transient counters describe a subset of process time. They omit front-end work such as model loading.

The optional `--model-bins` switch on `grade` and `batch` runs just the geometry probe and the selected transient. It does **not** automatically run the full waveform comparison. Ineligible circuits and failed probes use the original library. A failed selected simulation remains a failure. Check `model_bins_selected`, `model_bins_bypassed` and `timings.jsonl`. DC stays on the original library. The experiment requires ngspice and disallows the replay cache. Validate against a reference on each workload and inspect [the recorded-measure comparison](compare.md) separately. Use unmodified reference runs for final decisions.
