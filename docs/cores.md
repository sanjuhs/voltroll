# SKY130A extracted SRAM cores

[Aggregate observations](../benchmarks/cores.json) · [Parser and model selection](bins.md) · [Strict replay comparison](compare.md)

A solver setting made a large difference on these circuits. With the original KLU pivot threshold, the 16 × 16 one-write transients stopped early on all eight mismatch trials, even with a full model library. With `PIVREL=0.1` all eight finished on both libraries. This is a change in numerical pivot selection. It can affect Newton iteration counts, sampled voltages and the adaptive time grid. **It is opt-in and needs independent validation.**

## What ran

Two diagnostic layouts contained 16 rows of cross-coupled 6T cells and periodic well taps. Each used the regular Magic, KLayout MR, antenna and Netgen checks and flattened Magic resistance and capacitance extraction. An earlier sparse-tap layout failed DRC. The measurements below use a layout with tap stripes every two columns. Both sizes passed all four checks. Times are for the CPU physical flow on a shared four-vCPU worker.

| Columns | FETs | Resistors | Capacitors | Physical wall |
|---:|---:|---:|---:|---:|
| 8 | 768 | 1,637 | 1,675 | 10.79 s |
| 16 | 1,536 | 3,452 | 3,319 | 14.82 s |

These are bitcell cores with external word-line and bit-line drivers. No synthesized decoder, mask logic, integrated precharge circuit, sense amplifier, full clock path or macro output timing was graded. The private layouts, decks and data stay off the public repository. The public [electrical fixtures](rows.md) are separate reproducible experiments.

## Continuous operation

A 14.4 ns history on each extracted network used four initial writes, two partial writes and six reads, including retention checks. All twelve operations occurred in a single adaptive transient with no restart. Each device had an independent gate-offset voltage source with σ = 20 mV. The supply ramped to 1.8 V at SS, 125 °C. Word lines and bit lines were driven through 200 Ω and 100 Ω respectively. These test stimuli were designed for the diagnostic, so a pass says nothing about an actual compiler's addressing or output delay.

Each size ran eight independent mismatch vectors with `PIVREL=0.1` and selected libraries. All 16 completed. The two sizes' first trials were run separately, and the remaining 14 ran with four concurrent processes, taking 135.72 s as a group. Each process used one solver thread. The table gives per-process medians including the model-selection probe and the minimum signed bit-line differential across all eight trials.

| Core | Completed | Median | Correct sampled storage rails | Correct bit-line signs | Smallest differential |
|---|---:|---:|---:|---:|---:|
| 16 × 8 | 8 / 8 | **34.79 s** | 1,536 / 1,536 | 384 / 384 | 14.47 mV |
| 16 × 16 | 8 / 8 | **36.50 s** | 3,072 / 3,072 | 768 / 768 | 13.08 mV |

Storage tests used 20% and 80% supply limits at 1.19 ns in each 1.2 ns cycle. Read polarity was checked at 0.75 ns. Positive differential alone does not guarantee a practical sense amplifier can resolve it.

For the first mismatch vector of each size, the full and selected libraries ran the same KLU policy. Both comparisons matched every saved FP64 value including time, every named measurement and all sampled logic. These were single pairs, selected first, with other host activity.

| Core | Full library | Selected plus probe | FP64 values per plot | Named measures |
|---|---:|---:|---:|---:|
| 16 × 8 | 46.94 s | 30.53 s | 4,720,896 | 288 |
| 16 × 16 | 51.91 s | 31.95 s | 8,886,150 | 576 |

A second factorization algorithm, ngspice SPARSE 1.3, gave a maximum sampled voltage difference of 0.342 µV for 16 × 8 and 0.013 nV for 16 × 16. The smaller core had a different time grid, so its full waveform comparison is absent. For 16 × 16 both had 806 points, with a maximum pointwise voltage difference of 28 nV. A further `PIVREL=1` check changed the 16 × 8 grid and reduced that single run to 14.36 s. It increased the 16 × 16 time to 36.54 s. It is outside the replay option.

## One-write tests and convergence

The shorter workload used a 50 ps supply ramp and one write to row zero in a 1.2 ns transient. Each measurement set includes both storage nodes on three rows. Only the addressed row has a defined target after power-up. Each column count used eight deterministic independent mismatch vectors, reused across configurations within that size. The default full and selected controls alternated order. The pivot and SPARSE series ran separately. Host contention and run order limit timing comparisons.

| Core | Default full | Default selected | Pivot 0.1 full | Pivot 0.1 selected |
|---|---:|---:|---:|---:|
| 16 × 8 | 27.39 s | 14.47 s | 9.71 s | **2.61 s** |
| 16 × 16 | 0 / 8 completed | 0 / 8 completed | 17.13 s | **6.26 s** |

Medians for selected models include the corresponding geometry probe. The 16 × 8 default and pivot observations differ by about 10.5×, **with different numerical trajectories**. The maximum change in a named voltage was 0.233 mV. All written rails remained correct. Each fixed pivot setting produced bit-identical full vs selected results whenever both completed. Every pivot 0.1 run accepted 88 timepoints and rejected zero. All 16 default 16 × 16 processes failed with timestep underflow, so there is no default speed ratio for that size.

SPARSE 1.3 completed all 16 one-write trials. The largest difference from pivot 0.1 across named voltages was 0.63 nV. Over all common timepoints the largest internal voltage difference reached 68.1 µV and the largest current difference reached 2.39 nA. This distinguishes sampled behavior from strict waveform identity. Reducing the maximum time step, tightening charge tolerances, disabling bypass and trying trapezoidal integration did not recover the first failing 16 × 16 case in separate diagnostics.

A separate initialized single-write case used TT 27 °C, 1.8 V without mismatch. Full library, selected library and selected plus [row scan](rows.md) matched all 322,096 and 652,146 saved values. The row-patched selected runs took 3.04 s and 5.70 s excluding the selector. At SS 125 °C and 1.6 V with per-device mismatch, the initialized case failed at the first timepoint on 16 × 16 and at 15.6 ps on 16 × 8 with both default stock and accelerated builds. With pivot 0.1 both then completed. A separate 16 × 16 paired profile with the indexed build took 23.67 s full and 5.11 s selected plus 0.16 s preparation. Its two plots and 96 measurements matched exactly. This last experiment changed both the operating conditions and initialization relative to the ramp cases.

## Why a pivot changes convergence

At each Newton iteration the solver factors a sparse linearization of Kirchhoff's equations and the device equations. A tiny diagonal pivot relative to the largest available entry in its column can magnify round-off. In ngspice 47, [KLU receives the relative pivot tolerance](https://github.com/ngspice/ngspice/blob/a80f6e3e95d51534905b1f23410a951802666656/src/maths/KLU/klusmp.c#L710) during reordering. Raising the diagonal acceptance threshold from 0.001 to 0.1 makes KLU more willing to move away from a small diagonal. This can change fill-in, residuals, Newton convergence and timestep rejection. The experiment kept Gear, RELTOL, ABSTOL, VNTOL, all offset sources and every extracted R and C unchanged. The observed benefit depends on the circuit.

## Reproduce on a trusted worker

For a trusted flattened transient conforming to the [model selection contract](bins.md), run the following with ngspice 47 and an absolute extracted include path. Both arms receive the same pivot setting. Compare against an ordinary profile without the flag when it converges. Keep the raw plots private.

```sh
python -m voltroll.profile "$DECK" --out runs/pivot-pair --klu-pivot --pairs 2
```

For private replays, `--klu-pivot` works with `grade` and `voltroll.batch`. It runs only on eligible fresh ngspice transients. It skips DC sweeps, leaves unknown option lines unchanged and refuses caching and Xyce. Use `pivot_applied` and `pivot_bypassed` to check coverage. Keep a separate fresh control. The comparison checks that the recorded change is exactly the permitted pivot edit and still requires exact agreement of the named measurements and verdict. Any drift requires review.


### Independent ROM replay

On an extracted 1,236-device ROM with a short synthetic TT read, the private grade adapter completed generation, layout checks, LVS, PEX and a 16-bit read. A fresh baseline took 30.98 s. The trial with model selection and pivot 0.1 took 22.67 s, including 13.10 s of solver work. Both verdicts passed. Eleven of sixteen named voltages changed by up to 13.6 pV and the exact replay comparator reported unequal. The [model-selection-only replay](benchmarks.md#cpu-model-loading-and-replay) preserved the printed measurements. Keep pivot changes separate from bit-identical optimizations.

## What happened at 32 × 32

A separate 1,024-bitcell core passed Magic DRC, KLayout MR DRC, antenna and Netgen LVS. Physical checks including Magic RC extraction took 32.85 s. Extraction produced 6,144 FETs, 18,111 resistors and 14,523 explicit capacitors. The larger core had distributed word-line resistance.

The 1.2 ns SS mismatch transient stalled around 5.48 ps with the supply still rising. The full-library indexed build with PIVREL=0.1 reached its 280 s limit. Selected-library tests with PIVREL=0.1 and SPARSE 1.3 each timed out at 270 s. The selected-library PIVREL=1 run aborted on timestep underflow. **No successful transient timing or speed ratio is available for this extraction.** A physical pass alone did not establish that the extracted network was suitable for timing.

A [read-only capacitor audit](pex.md#check-the-sign-of-the-explicit-capacitor-network) identified 33 signed negative components. With both ideal supply nodes held fixed, the 32 word lines still had negative explicit capacitance diagonals. The most negative was −329.85 fF. This proves a negative-energy direction in the explicit capacitor subnetwork under a free-node voltage perturbation. It does not identify the cause of timestep failure in the complete MOS system. Neither of the smaller extracted cores had a negative free-node diagonal. No capacitor was removed, clipped or silently replaced. Recheck the extractor's capacitance redistribution for split word lines before investing in another long run.
