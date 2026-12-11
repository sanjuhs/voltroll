# MOS connectivity prefilter

Use this experiment to prioritize debugging of two **already flattened** networks. Every official comparison still goes through extraction and the PDK-configured Netgen LVS flow. This routine has two possible outcomes.

* `different` means the supplied graphs cannot be isomorphic under the specified labels and terminal symmetries. Check the input conventions before treating this as a design error.
* `unresolved` means the signatures agree. Further verification is necessary. A six-device ring and two three-device rings can have the same signature for every number of rounds. The tests include this example.

## Inputs

Both sides need identical pin names, model class policy and device normalization. Give a single flat `.subckt top ...` through `.ends`, or bare transistor lines with the external pin list. The SPICE ground token `0` is always anchored. Case and external pin order are ignored. Pins absent from all transistor cards are still counted. Internal nodes may be renamed. For an asymmetric device whose source and drain need distinct roles, use the reference verifier directly.

The parser accepts simple `Mname drain gate source body model` cards with optional single-token `key=value` fields. Explicitly declare four-terminal `X` wrapper names in the model-to-class mapping. Their terminals must follow the same order. This parser ignores all properties, including width, length and multiplicity. It rejects unsupported cards, continuations, nested hierarchy and model includes. Use a trusted flattened MOS export, without a simulator title or control statements. Never strip RC, merge nodes, normalize parallel devices or reinterpret a device type just to obtain equal signatures. Extracted and schematic netlists can differ structurally under legitimate foundry reductions.

```python
from voltroll.lvs import parse_spice, screen

ports = ("y", "a", "vss")
classes = {"nmos": "n", "sky130_fd_pr__nfet_01v8": "n"}
a = parse_spice("M1 y a vss vss nmos", pins=ports, classes=classes)
b = parse_spice("X8 vss a y vss sky130_fd_pr__nfet_01v8", pins=ports, classes=classes)
print(screen(a, b))                   # unresolved
print(screen(a, b, backend="cuda"))   # requires CuPy and a CUDA device
```

## Algorithm

The bipartite graph has net vertices and transistor vertices. Give internal nets a common starting label. Use distinct stable name hashes for external nets and for transistor classes. One Weisfeiler–Lehman style round has two phases.

1. One thread per transistor combines its previous colour with a sum of mixed neighbour colours. Gate and body use distinct role tags. Drain and source share a tag. Each thread contributes its new colour to the four incident nets using role-tagged unsigned 64-bit atomic addition.
2. One thread per net folds the accumulated value into the old net colour. The kernel boundary separates the two phases. Unsigned wraparound makes addition equivalent modulo 2⁶⁴ for every thread order. The CPU reference uses NumPy indexed accumulation, preserving repeated contacts.

The two colour arrays are sorted separately on the host. Every allowed graph isomorphism preserves initial labels, role-tagged neighbour multisets and hence the new labels after each phase. Different multisets after any fixed number of rounds disprove such an isomorphism. Finite-depth refinement, commutative sums, symmetries and hash collisions can hide mismatches. The two kernels do linear work per round and use linear storage. Shared power rails may cause atomic contention.

## Run the benchmark

```sh
python -m pip install -e '.[cuda,test]'
python -m pytest -q tests/test_lvs.py
PYTHONPATH=. python scripts/bench_lvs.py
```

Use `--cpu-only` to run without a GPU. One batch covers three synthetic 128 × 256 arrays of six-transistor cells, each with 196,608 transistors and 66,178 nets. The first graph is the reference, the second reverses device order, renames internal nodes and exchanges source and drain, and the third also rewires one gate. The benchmark checks both controls and compares all CPU and GPU colour values for the first and five warm batches. It prints one JSON object. The warm speedup is the ratio of the CPU and CUDA median signature times for the three parsed graphs, including input validation, transfers and host sorting. Graph generation and parsing are reported separately. The first CUDA time includes initialization and any runtime compilation. No layout extraction, Netgen matching or grading time is represented.
