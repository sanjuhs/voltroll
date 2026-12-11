# Antenna area preflight

Use this advisory screen when a trusted geometry and connectivity extractor already supplies the relevant conductor and gate areas for **each fabrication stage**. Atomic area sums and comparisons can run on CUDA. Magic `antennacheck` remains mandatory. A clean result here cannot approve a layout.

```python
from voltroll.antenna import CUDAQuery, EXCEEDS, cpu, prepare

plan = prepare(
    gate=[2, 0, 1],
    conductor=[[6, 1, 5], [3, 5, 1], [6, 3, 1]],
    limits=[[3, 1], [3, 1], [3, 1]],
    merges=[(1, 0, 1), (2, 1, 2)],
)
reference = cpu(plan)
query = CUDAQuery(plan)
result = query.run()
print((result.status == EXCEEDS).nonzero())
```

Number stages and initial conductor islands from zero. Every gate belongs to exactly one initial island. Supply disjoint area contributions in a common integer unit. For a sidewall rule the effective conductor area might be exposed perimeter times film thickness. For a surface rule it might be the union of exposed shapes. Apply the appropriate deck definitions upstream. Never count the same contribution twice when two islands join.

An edge `(s, a, b)` joins islands a and b at stage s and all later stages. The host computes connected components, assigning each its smallest original island ID. Transitive, duplicate and cyclic links are supported. A jumper introduced late cannot rescue earlier exposure. Independent conductor rows describe the contribution for that particular stage. The helper never carries metal area forward automatically.

For a component with total gate area G, exposed area A and limit P/Q, the comparison is `A × Q > G × P`. Equality is within the supplied limit. Validated bounds ensure all sums and products fit signed 64-bit integers. Oversized inputs can be rejected conservatively even when every individual component would fit. Gate and conductor totals occupy the representative's column at each stage.

| Status | Meaning |
| --- | --- |
| `EXCEEDS` | Above the specified ratio. Check the original geometry and rule. |
| `WITHIN` | Ratio at or below the supplied limit. |
| `NO_GATE` | No gate area at this stage. No ratio is available. |
| `MERGED` | Read this component's totals at `plan.roots[stage, island]`. |

This model has no automatic GDS extraction, layer ordering, exposed-edge calculation, area deduplication, antenna diode credit, tie-down treatment, diffusion-dependent rules, changing gate participation or process-specific exemptions. Final net labels alone erase intermediate connectivity. Use this screen only for rules whose input assumptions are known.

## Reproduce the comparison

Install the project's `cuda` extra on a CUDA 12 host. Run `PYTHONPATH=. python scripts/bench_antenna.py` from the source root. It requires a real CUDA device. The JSON reports four synthetic cases including strict equality, values above FP64 integer precision, cyclic joins, unconnected gates, 131,072 independent islands, six stages and 8,192 randomized joins. It checks every returned total and status against NumPy and exits on discrepancies. The tests also compare NumPy with independent graph traversal and arbitrary-precision sums.

`prepare_ms` measures one host preprocessing pass. Other times are warm medians in milliseconds over five calls, excluding preparation. `cpu_ms` includes NumPy output allocation. `cuda_resident_ms` measures queued CUDA work through stream synchronization with arrays resident. `cuda_transfer_ms` measures a fresh query including device copies, allocation, kernels and all result downloads. Initial kernel compilation and the upstream extractor are outside those timings. The resident benchmark reuses the same fixed inputs to isolate kernel time. The transfer-inclusive result better represents a fresh input table. Neither is a measured change to MacroGen grading latency.
