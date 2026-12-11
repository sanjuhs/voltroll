"""Find a negative stored-energy witness in the explicit PEX capacitors."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from .pex import parse


def audit(text, fixed=()):
    """Test unit node-voltage perturbations with the other nodes held fixed.

    This checks the capacitor subnetwork only. Negative components can be
    harmless after aggregation. A positive diagonal is insufficient for PSD.
    """
    circuit = parse(text)
    fixed = {name.lower() for name in fixed}
    if fixed.difference(circuit.names):
        raise ValueError("unknown fixed node")
    fixed.add("0")
    entries = defaultdict(list)
    caps = circuit.capacitors
    negative = 0
    for pair, value in zip(caps.ends, caps.value, strict=True):
        negative += int(value < 0)
        for node in pair:
            if circuit.names[node] not in fixed:
                entries[int(node)].append(float(value))
    witnesses = 0
    worst = 0.0
    for values in entries.values():
        diagonal = math.fsum(values)
        magnitude = math.fsum(map(abs, values))
        if diagonal < -32 * math.ulp(magnitude):
            witnesses += 1
            worst = min(worst, diagonal)
    if witnesses:
        result = "negative_diagonal"
    elif negative:
        result = "inconclusive"
    elif not len(caps.value):
        result = "no_explicit_capacitors"
    else:
        result = "nonnegative_components"
    return {
        "result": result,
        "capacitors": len(caps.value),
        "negative_components": negative,
        "free_nodes_with_capacitance": len(entries),
        "negative_diagonals": witnesses,
        "most_negative_diagonal_f": worst if witnesses else None,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("netlist", type=Path)
    p.add_argument("--fixed", nargs="+", default=[], help="ideal fixed voltage nodes")
    args = p.parse_args(argv)
    report = audit(args.netlist.read_text(), args.fixed)
    print(json.dumps(report, allow_nan=False))
    if report["negative_diagonals"]:
        return 1
    return 0 if report["result"] == "nonnegative_components" else 2


if __name__ == "__main__":
    raise SystemExit(main())
