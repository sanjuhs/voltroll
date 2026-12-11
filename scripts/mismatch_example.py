"""Generate a synthetic 6T array with one independent DC gate offset per FET.

This is a matrix-capture fixture. It does not implement a functional SRAM macro.
"""

import argparse
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=26)
    parser.add_argument("--cols", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sky130", type=Path, help="combined sky130.lib.spice, with HSA mode"
    )
    args = parser.parse_args()
    if min(args.rows, args.cols) < 1:
        parser.error("rows and cols must be positive")
    rng = random.Random(args.seed)
    lines = [
        "* Synthetic SRAM matrix-capture fixture",
        ".option klu method=gear reltol=2e-3 abstol=1e-12 vntol=1e-6",
        ".temp 125",
        "Vdd vdd 0 1.6",
        "Vrd rd 0 PULSE(0 1.6 10p 5p 5p 30p 60p)",
    ]
    if args.sky130:
        lines.append(f'.lib "{args.sky130.resolve(strict=True)}" ss')
    else:
        lines.extend(
            [".model n nmos level=54 vth0=0.45", ".model p pmos level=54 vth0=-0.45"]
        )
    fet = 0
    for r in range(args.rows):
        drive = "rd" if r == 0 else "0"
        for c in range(args.cols):
            name = f"{r}_{c}"
            wl, bl, bar = "w" + name, "b" + name, "a" + name
            q, qb = "q" + name, "qb" + name
            prev = drive if c == 0 else f"w{r}_{c - 1}"
            lines.extend([f"Rw{name} {prev} {wl} 5", f"Cw{name} {wl} 0 4f"])
            for line in (bl, bar):
                prev = "vdd" if r == 0 else f"{line[0]}{r - 1}_{c}"
                lines.extend([f"R{line} {prev} {line} 10", f"C{line} {line} 0 4f"])
            lines.extend(
                [f"C{q} {q} 0 2f", f"C{qb} {qb} 0 2f", f".ic v({q})=1.6 v({qb})=0"]
            )
            for d, g, s, model in (
                (q, qb, "0", "n"),
                (q, qb, "vdd", "p"),
                (qb, q, "0", "n"),
                (qb, q, "vdd", "p"),
                (q, wl, bl, "n"),
                (qb, wl, bar, "n"),
            ):
                delta = rng.gauss(0, 0.02)
                bulk = "0" if model == "n" else "vdd"
                nodes = f"{d} gate{fet} {s} {bulk}"
                lines.append(f"Vtv3mis_{fet} {g} gate{fet} DC {delta:.6f}")
                if args.sky130:
                    lines.append(
                        f"X{fet} {nodes} sky130_fd_pr__{model}fet_01v8 w=1 l=0.15"
                    )
                else:
                    lines.append(f"M{fet} {nodes} {model} w=1u l=0.15u")
                fet += 1
    lines.extend([".tran 1p 60p", ".meas tran sample FIND v(q0_0) AT=45p", ".end"])
    with args.output.open("x") as output:
        output.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
