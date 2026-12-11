"""Capture one real Newton system from each independent public SRAM fixture run."""

import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

EXPECTED = "48de7c677e2c6e7d09b2559279de9f818be71010a4aa933d728eb4db3b133c84"


def main():
    root, executable, library = [
        Path(name).resolve(strict=True) for name in sys.argv[1:]
    ]
    if hashlib.sha256(library.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("unexpected combined library hash")
    generator = Path(__file__).resolve().parents[2] / "scripts/mismatch_example.py"

    started = time.monotonic()
    base = generator.parent.parent
    rows = int(os.environ.get("BATCH_ROWS", "6"))
    cols = int(os.environ.get("BATCH_COLS", "8"))
    fast = os.environ.get("BATCH_FAST", "0")
    workers = int(os.environ.get("BATCH_WORKERS", "4"))
    if not (
        1 <= rows <= 256
        and 1 <= cols <= 256
        and 1 <= workers <= 8
        and fast in ("0", "1")
    ):
        raise ValueError("invalid BATCH_ROWS, BATCH_COLS, BATCH_WORKERS or BATCH_FAST")
    if fast == "1":
        # This public generator has fixed W, L and temperature for every size.
        # Validate the selected bins on a separate small fixture with stock PDK.
        sys.path.insert(0, str(base))
        from voltroll.bins import verify

        os.environ["PATH"] = str(executable.parent) + os.pathsep + os.environ["PATH"]
        trial = root / "probe.sp"
        subprocess.run(
            [
                sys.executable,
                str(generator),
                str(trial),
                "--rows",
                "2",
                "--cols",
                "2",
                "--seed",
                "101",
                "--sky130",
                str(library),
            ],
            check=True,
        )
        verified = verify(trial, root / "models")
        if len(verified["models"]) != 2:
            raise ValueError(
                "expected one model per polarity in fixed-geometry fixture"
            )
        library = root / "models" / "slim.lib"

    def capture(seed):
        work = root / str(seed)
        work.mkdir(mode=0o700)
        (work / ".spiceinit").write_text(
            "set ngbehavior=hsa\nset ng_nomodcheck\nset num_threads=1\n"
        )
        subprocess.run(
            [
                sys.executable,
                str(generator),
                "example.sp",
                "--seed",
                str(seed),
                "--rows",
                str(rows),
                "--cols",
                str(cols),
                "--sky130",
                str(library),
            ],
            cwd=work,
            check=True,
        )
        if fast == "1":
            devices = [
                line
                for line in (work / "example.sp").read_text().splitlines()
                if line.startswith("X")
            ]
            if len(devices) != 6 * rows * cols or any(
                not re.fullmatch(
                    r"X\d+ \S+ \S+ \S+ \S+ sky130_fd_pr__[np]fet_01v8 w=1 l=0\.15", d
                )
                for d in devices
            ):
                raise ValueError("unexpected geometry in benchmark fixture")
        env = dict(
            os.environ,
            VOLTROLL_LINEAR=str(root / "capture.so"),
            VOLTROLL_CAPTURE=str(work / "matrix.bin"),
            OMP_NUM_THREADS="1",
            OMP_THREAD_LIMIT="1",
        )
        log = work / "capture.log"
        with log.open("x") as out:
            result = subprocess.run(
                [str(executable), "-b", "example.sp"],
                check=False,
                cwd=work,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=360,
            )
        data = log.read_text(errors="replace")
        if fast == "1":
            if (
                result.returncode != 78
                or "voltroll_matrix_only" not in data
                or not (work / "matrix.bin").is_file()
            ):
                raise RuntimeError(f"fast capture failed, inspect {log}")
            return
        samples = re.findall(r"(?m)^sample\s*=\s*([-+.0-9eE]+)\s*$", data)
        if (
            result.returncode
            or len(samples) != 1
            or not (-0.1 < float(samples[0]) < 2.0)
            or "Using KLU as Direct Linear Solver" not in data
            or not re.search(
                r"voltroll_linear accepted=0 fallback=[1-9]\d* rejected=0", data
            )
            or not (work / "matrix.bin").is_file()
        ):
            raise RuntimeError(f"ngspice capture failed, inspect {log}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(capture, range(1, 9)))
    capture_seconds = time.monotonic() - started
    executable = root / "bench"
    result = subprocess.run(
        [str(executable), *[str(root / str(i) / "matrix.bin") for i in range(1, 9)]],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    report.update(
        rows=rows,
        cols=cols,
        fets=6 * rows * cols,
        workers=workers,
        matrix_only=fast == "1",
        capture_s=round(capture_seconds, 3),
    )
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
