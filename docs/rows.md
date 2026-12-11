# Batched initial-condition rows in ngspice 47

[Patch](../native/patch_rows.py) · [Row algorithm](../native/vr_rows.h) · [Scaling experiment](../scripts/bench_rows.py) · [Observed runs](../benchmarks/rows.json)

## Measured scaling

**The 32 × 32 array took 81.61 seconds with stock ngspice and 19.48 seconds with the row patch, a 4.19× wall-time ratio.** Every saved FP64 value matched across the four runs at each size. Each row below compares two runs per build on a shared Linux host with a four-CPU quota. The table uses median process times. The value count is for one complete plot and includes the time axis.

| Cells | FETs | Prescribed nodes | Stock (s) | Patched (s) | Stock / patched | Values per plot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × 4 | 96 | 32 | 0.215 | 0.196 | 1.10× | 45,765 |
| 8 × 8 | 384 | 128 | 1.388 | 1.820 | 0.76× | 181,845 |
| 16 × 16 | 1,536 | 512 | 6.003 | 3.661 | 1.64× | 726,165 |
| 32 × 32 | 6,144 | 2,048 | 81.609 | 19.475 | 4.19× | 2,903,445 |

The smaller cases illustrate the uncertainty from contention. The 8 × 8 patched median was slower, and even the stock 8 × 8 runs ranged from 0.838 to 1.939 seconds. Other workloads shared the machine. The 32 × 32 stock runs took 83.27 and 79.95 seconds, versus 21.52 and 17.43 seconds for the patched runs. The median all-phase matrix load counter dropped from 61.798 to 4.974 seconds. Subtracting transient matrix loading leaves an estimated 53.708 versus 0.191 seconds of other loading, consistent with reduced initialization work.

The two executables used the same source tag, build settings and startup scripts. The waves include a short 60 ps transient and exclude macro peripherals. The benefit depends on the number of prescribed nodes and the share of wall time taken by initialization. Do not extrapolate the ratio to a multi-nanosecond extracted SRAM grade or general BSIM4 speed.

## Why initialization can dominate

An SRAM array can prescribe two voltages per bitcell with `.ic`. Before entering the transient, ngspice can revisit these prescribed voltages during operating point iterations. The cost applies even if the requested transient is very short.

In [ngspice 47 CKTload](https://github.com/ngspice/ngspice/blob/a80f6e3e95d51534905b1f23410a951802666656/src/spicelib/analysis/cktload.c), the standard helper walks every node separately for each selected row. The [KLU implementation of SMPfindElt](https://github.com/ngspice/ngspice/blob/a80f6e3e95d51534905b1f23410a951802666656/src/maths/KLU/klusmp.c#L1821) searches a compressed sparse column for the requested row. With k prescribed rows, n unknowns and z stored entries, those searches can cost O(k(n + z)) per initialization pass.

The optional patch marks selected rows and branch-current columns in one byte per index. It validates the sparse structure and then visits the stored entries by column. For a selected row it preserves each entry in a branch-current column and sets a flag recording the presence of that column. It clears the other entries of that row. The original ngspice code still applies diagonal and right-hand-side updates using those flags. This costs O(n + z) time and O(n) auxiliary storage per pass. The structure is rechecked at each call. The implementation also handles `.nodeset` separately. This benchmark exercises `.ic`.

The fast path requires real KLU matrices, at least four selected nodes, one-to-one numbering, consistent diagonal pointers and sorted unique entries. Unsupported cases and allocation failures return to the native scan before the matrix has been changed. The patch leaves device evaluation, KLU factorization and transient stepping intact. It does not bypass the initial operating point.

## Reproduce the comparison

Follow the [build prerequisites and PDK instructions](reference.md). From a source checkout, use the same compiler, optimization settings and runtime for both builds. The paths below assume empty build directories and the common PDK in `build/pdks`.

```sh
JOBS=4 scripts/build-ngspice.sh stock
JOBS=4 scripts/build-ngspice.sh rows
export SPICE_SCRIPTS="$PWD/build/ngspice-stock/share/ngspice/scripts"
mkdir -p runs
python -m scripts.bench_rows \
    --stock "$PWD/build/ngspice-stock/bin/ngspice" \
    --rows "$PWD/build/ngspice-rows/bin/ngspice" \
    --library "$PWD/build/pdks/sky130A/libs.tech/combined/sky130.lib.spice" \
    --pairs 2 --timeout 120 --output runs/rows.json
python -m pytest -q tests/test_bench_rows.py
```

The runner generates [a synthetic array](../scripts/mismatch_example.py) at SS, 125 °C and 1.6 V. Each cell has six FETs and two initialized storage nodes. Independent gate offset sources use seed 42 and 20 mV standard deviation. Both builds use the same preselected N and P model cards, bin 32 for W = 1 µm and L = 0.15 µm. This isolates the effect of the row patch from [library selection](bins.md). Model preparation takes place once outside the timers. No GPU plugin is loaded.

Each size runs in stock, patched, patched, stock order with a fresh process and one thread each. Each trial covers 60 ps and one 45 ps measurement. The harness checks the full binary plot digest, vector and point counts, finite measurements, equation and nonzero counts, accepted and rejected steps, and transient iterations. It requires agreement across both builds and repeats. Failures remain in the record and prevent reporting a ratio for the affected size. A complete successful receipt must have both `complete` and `all_equal` set to true.

Process wall time includes model loading, setup, simulation and writing the raw plot. All-phase matrix load time is ngspice's `Matrix load time` counter. Transient load time is a subset. The difference helps locate work before transient stepping, but no timer in this experiment measures the new scan alone. Counters can overlap and should not be added to obtain elapsed time.
