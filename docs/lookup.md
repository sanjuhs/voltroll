# Model lookup on large SKY130A arrays

[Linear-time initialization](rows.md) · [Parser patch](../native/patch_lookup.py) · [Index implementation](../native/vr_lookup.h) · [Paired observations](../benchmarks/lookup.json) · [Larger cases](../benchmarks/large.json)

On a short transient it can take longer to expand and bind transistor models than to solve the circuit. The optional `indexed` build combines the row scan with a parser optimization in ngspice 47. It works with both full and selected libraries. It neither merges devices nor changes model cards.

## Why lookup grows expensive

The SKY130A wrappers can create a separately named model for every instance. For a binned model named `cell:device.32`, ngspice's `INPgetModBin` normally walks the model list to find candidates for `cell:device`. Each model's keywords are also scanned against the device's parameter descriptors. Both loops repeat many times.

The new index groups candidates by the part of the name before the final dot. The bucket chain preserves the original priority, including overlapping bins. The original ngspice name matcher, type checks, range logic, W/L selection and model creation still run on those candidates. Hash collisions add comparisons and cannot select a different model. A separate bounded table maps each parameter keyword to its first matching descriptor. Initialization and teardown surround the main instance parsing pass. Changed model-list heads, allocation failure and unsupported tables retain the respective original searches.

For M models and D device instances, a full scan may need O(DM) name tests. Building the index takes O(M) entries plus the cost of reading the names. Normal queries cost the length of the key and the candidate chain. A heavily colliding table can still require a full scan. The patch is hash-locked to two upstream source files and intended for isolated batch processes. Do not assume compatibility with other ngspice releases, dynamic device registration or interactive sessions.

## Observations

Same 60 ps initialized SS 125 °C circuit family as the [row benchmark](rows.md). The first four cases used two runs per arm in ABBA order on a shared CPU host. Only the lookup index differs within a pair. Each case matched all saved values, named voltage, timestep grid, equation and step counts.

| Cells | Library | Rows median | Rows + index median | Ratio |
|---|---|---:|---:|---:|
| 4 × 4 | Full | 5.848 s | 5.403 s | 1.08× |
| 16 × 16 | Full | 17.148 s | 13.694 s | 1.25× |
| 16 × 16 | Selected | 3.358 s | 2.820 s | 1.19× |
| 32 × 32 | Selected | 20.208 s | 14.664 s | 1.38× |

The largest CPU transients ran **once per configuration**, at different times and levels of host contention. No stock speedup can be inferred from these observations. Each used preselected models, accepted 81 points, and rejected zero. The two 64 × 64 plots had identical binary digests and measurements. That case has 192,517 circuit equations. The linear-system capture has one fewer unknown because the two counts use different ground conventions.

| Cells | FETs | Build | Total | Expansion counter | Saved FP64 values |
|---|---:|---|---:|---:|---:|
| 48 × 48 | 13,824 | Rows | 61.29 s | 29.38 s | 6,532,245 |
| 64 × 64 | 24,576 | Rows | 150.31 s | 71.32 s | 11,612,565 |
| 64 × 64 | 24,576 | Indexed | 88.12 s | 12.90 s | 11,612,565 |

These are coupled transistor-level simulations with explicit offset sources and synthetic RC lines. They test one short pulse. The [extracted cores](cores.md) have a different network and workload.

## Reproduce

Use the [build prerequisites](reference.md), the public PDK and separate empty prefixes. Model selection in this experiment is specific to the generated geometry. Set aside at least a few GiB of free RAM and scratch space per running instance. Run the comparisons sequentially.

```sh
JOBS=4 scripts/build-ngspice.sh rows
JOBS=4 scripts/build-ngspice.sh indexed
export SPICE_SCRIPTS="$PWD/build/ngspice-rows/share/ngspice/scripts"
export LIB="$PWD/build/pdks/sky130A/libs.tech/combined/sky130.lib.spice"
mkdir -p runs
python -m scripts.bench_lookup large \
  --rows "$PWD/build/ngspice-rows/bin/ngspice" --library "$LIB" \
  --output runs/large.json
python -m scripts.bench_lookup lookup \
  --rows "$PWD/build/ngspice-rows/bin/ngspice" --library "$LIB" \
  --indexed "$PWD/build/ngspice-indexed/bin/ngspice" \
  --large-reference runs/large.json --output runs/lookup.json
```

The published measurements came from development runs using the same fixture and trial helpers. The packaged runner adds explicit reference and grid checks and may emit additional fields.
