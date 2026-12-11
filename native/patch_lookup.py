"""Accelerate model and parameter lookup during ngspice 47 instance parsing."""

import argparse
import hashlib
import shutil
from pathlib import Path


def patch(root):
    parser = root / "src/spicelib/parser/inpgmod.c"
    front = root / "src/frontend/spiceif.c"
    expected = {
        parser: "8d200fa475406e3eb9f9a88a5ff2112c0a27b441aedea1a3e543017685f97a30",
        front: "c5de8e8c0a545b5bb098dbd05a540e93deb4f2743a7175c8711d144cbf219acd",
    }
    for path, digest in expected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"requires unmodified ngspice 47 {path.name}")
    src = parser.read_text()
    decl = "extern NGHASHPTR modtabhash;"
    src = src.replace(decl, decl + '\n#include "vr_lookup.h"')
    entry = "    IFparm *p = device->modelParms;"
    src = src.replace(
        entry,
        entry
        + """
    int count = *device->numModelParms;
    if (vr_map.table && p && count > 0 && count <= 2048)
        return vr_keyword(name, p, count);""",
    )
    loop = "    for (modtmp = modtab; modtmp; modtmp = modtmp->INPnextModel) {"
    src = src.replace(
        loop,
        """    int indexed = vr_map.heads && tab == vr_map.table && modtab == vr_map.first;
    vr_link *link = indexed ? vr_bucket(name) : NULL;
    for (modtmp = indexed ? (link ? link->candidate : NULL) : modtab; modtmp;
         modtmp = indexed ? ((link = link->next) ? link->candidate : NULL)
                          : modtmp->INPnextModel) {""",
        1,
    )
    control = front.read_text()
    pass2 = "    INPpas2(ckt, deck->nextcard, *tab, ft_curckt->ci_defTask);"
    control = control.replace(
        pass2,
        """    extern void vr_lookup_begin(INPtables *);
    extern void vr_lookup_end(void);
    vr_lookup_begin(*tab);
"""
        + pass2
        + "\n    vr_lookup_end();",
    )
    shutil.copyfile(
        Path(__file__).with_name("vr_lookup.h"), parser.with_name("vr_lookup.h")
    )
    parser.write_text(src)
    front.write_text(control)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    patch(cli.parse_args().source)
