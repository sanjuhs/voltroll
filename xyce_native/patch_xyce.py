#!/usr/bin/env python3
"""Add the optional VoltRoll ABI to a clean Xyce 7.10 source tree."""

import argparse
import hashlib
import shutil
from pathlib import Path

SOURCE = "2e684b9d63920b483f640d8c34a8d4f09127fdd7c390512a5510309d517b32fb"
HEADER = "82b36386881d855e51196e7b7e17be55fd8a4d5c6d361a99dd47d532659ae312"
GUARD = """
  // A successful external solve has no valid numeric Amesos factors.
  // Reuse may refer to an older Jacobian, so a fresh factorization here
  // would also be incorrect. Restrict this mode to fresh Newton solves.
  if (reuse_factors && voltrollStale_) {
    Report::UserFatal0() << "VoltRoll does not support factor reuse after offload";
    return -99;
  }
  bool voltrollSolved = false;
"""
SOLVE = """voltrollSolved = type_ == "KLU" && !transpose && voltroll::solve(*prob);
    if (voltrollSolved) voltrollStale_ = true;
    if (!voltrollSolved) {
      linearStatus = solver_->NumericFactorization();
      if (!linearStatus) voltrollStale_ = false;
    }"""


def replace(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"Unexpected Xyce source near {old}")
    return text.replace(old, new)


def patch(root):
    target = root / "src/LinearAlgebraServicesPKG"
    src, hdr = (target / ("N_LAS_AmesosSolver." + ext) for ext in ("C", "h"))
    for path, sha in ((src, SOURCE), (hdr, HEADER)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"Expected unmodified Xyce 7.10 {path.name}")
    source, header = src.read_text(), hdr.read_text()
    source = replace(
        source,
        "#include <Teuchos_Utils.hpp>",
        '#include <Teuchos_Utils.hpp>\n#include "epetra_solve.hpp"',
    )
    header = replace(
        header, "  bool repivot_;", "  bool repivot_;\n  bool voltrollStale_ = false;"
    )
    source = replace(
        source, "  int linearStatus = 0;", "  int linearStatus = 0;\n" + GUARD
    )
    source = replace(source, "linearStatus = solver_->NumericFactorization();", SOLVE)
    source = replace(
        source,
        "linearStatus = solver_->Solve();",
        "if (!voltrollSolved) linearStatus = solver_->Solve();",
    )
    local = Path(__file__).resolve().parent
    for inc in [
        local / "epetra_solve.hpp",
        local.parent / "native/vr_host.h",
        local.parent / "native/pattern.hpp",
    ]:
        shutil.copyfile(inc, target / inc.name)
    src.write_text(source)
    hdr.write_text(header)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyce", type=Path)
    patch(parser.parse_args().xyce)
