"""Compare every saved sample from the synthetic ngspice mismatch fixture."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


def read_raw(path):
    header, sep, data = path.read_bytes().partition(b"Binary:\n")
    fields = header.decode("utf-8").splitlines()
    if (
        not sep
        or "Flags: real" not in fields
        or "Plotname: Transient Analysis" not in fields
    ):
        raise ValueError("expected a real binary transient plot")
    count = int(next(x.split(":")[1] for x in fields if x.startswith("No. Points:")))
    width = int(next(x.split(":")[1] for x in fields if x.startswith("No. Variables:")))
    names = fields[fields.index("Variables:") + 1 :]
    values = np.frombuffer(data, dtype=np.float64).reshape(count, width)
    if (
        len(names) != width
        or width < 2
        or count < 2
        or names[0].split()[1] != "time"
        or not np.isfinite(values).all()
        or not np.all(np.diff(values[:, 0]) > 0)
        or not np.isclose(values[-1, 0], 60e-12, rtol=0, atol=1e-22)
    ):
        raise ValueError("bad plot or incomplete 60 ps transient")
    return names, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ngspice", type=Path, help="trusted patched executable")
    parser.add_argument("adapter", type=Path, help="trusted reduction plugin")
    parser.add_argument(
        "fixture", type=Path, help="trusted output of mismatch_example.py"
    )
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1")
    env.pop("VOLTROLL_LINEAR", None)
    env.pop("VOLTROLL_CAPTURE", None)
    results = {"full": [], "folded": []}
    peaks = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / ".spiceinit").write_text(
            "set ngbehavior=hsa\nset ng_nomodcheck\nset num_threads=1\n"
        )
        for index in range(args.pairs):
            plots = {}
            for name in list(results)[:: (-1 if index % 2 else 1)]:
                local = env.copy()
                if name == "folded":
                    local["VOLTROLL_LINEAR"] = str(args.adapter.resolve(strict=True))
                raw = folder / f"{index}-{name}.raw"
                cmd = [
                    str(args.ngspice.resolve(strict=True)),
                    "-b",
                    "-r",
                    str(raw),
                    str(args.fixture.resolve(strict=True)),
                ]
                start = time.perf_counter()
                proc = subprocess.run(
                    cmd,
                    env=local,
                    cwd=folder,
                    text=True,
                    capture_output=True,
                    check=True,
                    timeout=600,
                )
                spent = time.perf_counter() - start
                log = proc.stdout + proc.stderr
                if "Using KLU as Direct Linear Solver" not in log:
                    raise ValueError("KLU banner missing")
                entry = {"wall_s": spent}
                if name == "folded":
                    found = re.findall(
                        r"voltroll_linear accepted=(\d+) fallback=(\d+) rejected=(\d+)",
                        log,
                    )
                    if len(found) != 1 or not int(found[0][0]):
                        raise ValueError("no accepted hook solves")
                    entry.update(
                        zip(("accepted", "fallback", "rejected"), map(int, found[0]))
                    )
                results[name].append(entry)
                plots[name] = read_raw(raw)
            names, orig = plots["full"]
            other, folded = plots["folded"]
            if names != other:
                raise ValueError("different plot variables")
            np.testing.assert_allclose(orig[:, 0], folded[:, 0], rtol=0, atol=1e-22)
            np.testing.assert_allclose(
                orig[:, 1:], folded[:, 1:], rtol=1e-8, atol=1e-11
            )
            peaks.append(float(np.max(np.abs(orig[:, 1:] - folded[:, 1:]))))
    print(
        json.dumps(
            {
                "runs": results,
                "samples": orig.shape[0],
                "signals": orig.shape[1] - 1,
                "max_abs_delta": max(peaks),
                "median_wall_s": {
                    k: float(np.median([v["wall_s"] for v in entries]))
                    for k, entries in results.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
