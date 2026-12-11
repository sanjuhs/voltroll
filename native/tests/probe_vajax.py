"""Exercise only VAJAX's netlist converter, isolated from optional JAX imports."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from check_ngspice import circuit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Trusted unmodified VAJAX checkout")
    parser.add_argument("pdk", type=Path, help="Directory containing sky130A")
    args = parser.parse_args()
    converter = (args.checkout / "vajax/netlist_converter").resolve(strict=True)
    root = (args.pdk / "sky130A").resolve(strict=True)
    combined = root / "libs.tech/combined"
    paths = [
        combined,
        combined / "continuous",
        combined / "corners",
        combined / "corners/tt",
        combined / "rescap",
        root / "libs.ref/sky130_fd_pr/spice",
    ]
    flags = [arg for path in paths for arg in ["--sourcepath", str(path)]]
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "vajax").mkdir()
        (tmp / "vajax/__init__.py").touch()
        (tmp / "vajax/netlist_converter").symlink_to(
            converter, target_is_directory=True
        )
        (tmp / "inv.sp").write_text(circuit(combined / "sky130.lib.spice", "tt", 27))
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "vajax.netlist_converter.ng2vc",
                *flags,
                "inv.sp",
                "out.sim",
            ],
            cwd=tmp,
            env={**os.environ, "PYTHONPATH": directory},
            timeout=120,
            check=False,
        )
        if proc.returncode:
            raise SystemExit(proc.returncode)
        text = (tmp / "out.sim").read_text().lower()
        for name in ("vr_low", "vr_high", "vr_delay"):
            print(name, "present" if name in text else "missing")
        print(
            "Conversion completed. Simulator execution and measurement equivalence remain untested."
        )


if __name__ == "__main__":
    main()
