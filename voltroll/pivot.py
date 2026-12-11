"""One explicitly requested KLU pivot change on a trusted Gear transient."""

import re


def with_pivot(text):
    """Accept only the known analysis and option line. Keep everything else intact."""
    lines = text.splitlines(keepends=True)
    options = []
    transients = 0
    for i, line in enumerate(lines[1:], 1):
        words = line.lower().split()
        if not words or words[0].startswith("*"):
            continue
        if words[0] in (".option", ".options", ".opt"):
            options.append(i)
        elif words[0] == ".tran":
            transients += 1
        elif words[0] in (".dc", ".ac", ".control", ".op", ".step", ".alter", "+"):
            raise ValueError("unsupported analysis or continuation")
        if re.search(r"\bpivrel\b", line, re.IGNORECASE):
            raise ValueError("an explicit pivot is already present")
    if len(options) != 1 or transients != 1:
        raise ValueError("expected one KLU transient")
    i = options[0]
    if lines[i].lower().split() != [
        ".option",
        "klu",
        "method=gear",
        "reltol=2e-3",
        "abstol=1e-12",
        "vntol=1e-6",
    ]:
        raise ValueError("unrecognized ngspice settings")
    lines[i] = re.sub(
        r"\bklu\b", r"\g<0> pivrel=0.1", lines[i], count=1, flags=re.IGNORECASE
    )
    return "".join(lines)
