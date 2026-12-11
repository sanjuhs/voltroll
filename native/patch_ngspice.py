#!/usr/bin/env python3
"""Install a narrow, opt-in solve hook in a fresh ngspice 47 source tree."""

import argparse
import hashlib
import shutil
from pathlib import Path

NIITER_SHA256 = "85ed2001b0f4589e43a1e4d11f1fafc8a30f90d25d8ad361efe92c51a8e023a1"
HOOK = """
#ifdef KLU
#include <limits.h>
#include "vr_host.h"

static int vr_transient(CKTcircuit *ckt)
{
    KLUmatrix *a;
    unsigned int i, n;
    if (!ckt->CKTkluMODE || !(ckt->CKTmode & MODETRAN) ||
        ckt->CKTdiagGmin != 0.0 || ckt->CKTsenInfo || !vr_enabled())
        return 0;
    a = ckt->CKTmatrix->SMPkluMatrix;
    n = a->KLUmatrixN;
    if (!n || n > INT_MAX || a->KLUmatrixNZ > INT_MAX ||
        a->KLUmatrixIsComplex || !a->KLUmatrixNumeric ||
        !a->KLUmatrixNodeCollapsingNewToOld || a->KLUmatrixNrhs != n + 1)
        return 0;
    /* Never assume RHS indexing for collapsed nodes. */
    for (i = 1; i <= n; ++i)
        if (a->KLUmatrixNodeCollapsingNewToOld[i] != i)
            return 0;

    if (!vr_try_solve((int)n, (int)a->KLUmatrixNZ, a->KLUmatrixAp,
                      a->KLUmatrixAi, a->KLUmatrixAx, ckt->CKTrhs + 1,
                      a->KLUmatrixIntermediate))
        return 0;
    memcpy(ckt->CKTrhs + 1, a->KLUmatrixIntermediate, n * sizeof(double));
    return 1;
}
#endif
"""


def patch(root):
    src = root / "src/maths/ni/niiter.c"
    if hashlib.sha256(src.read_bytes()).hexdigest() != NIITER_SHA256:
        raise SystemExit("Expected unmodified ngspice-47 src/maths/ni/niiter.c")
    source = src.read_text()
    edits = [
        ('#include "ngspice/fteext.h"', '#include "ngspice/fteext.h"\n' + HOOK),
        ("int iterno = 0;", "int vr_solved;\n    int iterno = 0;"),
        (
            "            if (ckt->CKTniState & NISHOULDREORDER) {",
            "            vr_solved = 0;\n            if (ckt->CKTniState & NISHOULDREORDER) {",
        ),
        (
            "                error = SMPluFac(ckt->CKTmatrix, ckt->CKTpivotAbsTol,",
            """#ifdef KLU
                vr_solved = vr_transient(ckt);
#endif
                error = vr_solved ? 0 : SMPluFac(ckt->CKTmatrix, ckt->CKTpivotAbsTol,""",
        ),
        (
            "            SMPsolve(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsSpare);",
            "            if (!vr_solved)\n                SMPsolve(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsSpare);",
        ),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise SystemExit(f"Ambiguous patch anchor {old!r}")
        source = source.replace(old, new)
    shutil.copyfile(Path(__file__).with_name("vr_host.h"), src.with_name("vr_host.h"))
    src.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ngspice", type=Path)
    patch(parser.parse_args().ngspice)
