"""Install the optional linear-time initial-condition row scan in ngspice 47."""

import argparse
import hashlib
import shutil
from pathlib import Path

SHA = "80288e08e79ac19d9978d0448c7115c88c28efcd900fce7bd750f5f6f85a581a"


def patch(root):
    src = root / "src/spicelib/analysis/cktload.c"
    if hashlib.sha256(src.read_bytes()).hexdigest() != SHA:
        raise ValueError("requires unmodified ngspice 47 cktload.c")
    s = src.read_text()
    anchor = "static int ZeroNoncurRow("
    if s.count(anchor) != 1:
        raise ValueError("unexpected declaration")
    s = s.replace(anchor, '#include "vr_rows.h"\n\n' + anchor)
    for ic, field in enumerate(("nsGiven", "icGiven")):
        needle = (
            "            for (node = ckt->CKTnodes; node; node = node->next) {\n                if (node->"
            + field
            + ") {"
        )
        start = s.index(needle)
        end = s.index("\n            }\n", start) + len("\n            }")
        body = s[start:end]
        call = "if (ZeroNoncurRow("
        if body.count(call) != 1:
            raise ValueError("unexpected row scan")
        body = body.replace(
            call, "if (vr_flags ? vr_flags[node->number] : ZeroNoncurRow("
        )
        s = (
            s[:start]
            + f"            unsigned char *vr_flags = vr_clear_rows(ckt->CKTmatrix, ckt->CKTnodes, {ic});\n"
            + body
            + "\n            free(vr_flags);"
            + s[end:]
        )
    shutil.copyfile(Path(__file__).with_name("vr_rows.h"), src.with_name("vr_rows.h"))
    src.write_text(s)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    patch(cli.parse_args().source)
