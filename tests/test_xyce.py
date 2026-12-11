"""Unit and optional real-binary tests for single-deck parity."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from voltroll.xyce import expected_names, main, measurements, normalize_temperature

DECK = """* Single transient
.temp 125
.options timeint reltol=2e-3 abstol=1e-12 method=gear
Vin a 0 pulse(0 1 0 1n 1n 4n 10n)
R1 a b 5k
C1 b 0 1p
R2 b c 1k
C2 c 0 5p
.tran 1p 25n
.meas tran sample FIND v(c) AT=15n
.measure tran charge INTEG i(Vin) FROM=1n TO=25n
.end
"""

# Simulates the Xyce interface in error paths. The optional real test below
# also exercises the parser with the full Xyce output on a simple RC circuit.
STUB = """#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
if os.getenv('VOLTROLL_LINEAR'): print("voltroll_linear accepted=0 fallback=1 rejected=0")
print("Timing summary of 1 processor")
print("***** End of Xyce(TM) Simulation")
mode = Path(sys.argv[0]).name
if mode == "timeout": time.sleep(10)
if mode == "failed" and "-linsolv" not in sys.argv: sys.exit(1)
x = "0.0000001" if mode == "differ" and "-linsolv" in sys.argv else "0"
m = f"SAMPLE = {x}\\nCHARGE = -1.2e-12"
Path("input.cir.mt0").write_text(m)
print(m if mode != "omitted" else "CHARGE = -1.2e-12")
"""


class Parsing(unittest.TestCase):
    def test_temperature(self):
        for value in ("27", "-40", "125.0"):
            before = DECK.replace("125", value)
            after = normalize_temperature(before)
            self.assertEqual(after, before.replace(".temp ", ".options device temp="))
            self.assertEqual(normalize_temperature(after), after)
        for directive in (
            ".temp 27 125",
            ".temp nan",
            ".temp 1e999",
            ".temp {p}",
            ".temp 125\n.temp 27",
            ".temp 125\n.options device temp=125",
        ):
            with self.assertRaises(ValueError):
                normalize_temperature(DECK.replace(".temp 125", directive))

    def test_strict(self):
        names = expected_names(DECK)
        self.assertEqual(
            measurements("SAMPLE = 0\ncharge = -1e-14", names),
            {"sample": 0.0, "charge": -1e-14},
        )
        for raw in (
            "",
            "sample = NaN",
            "sample = 1e999",
            "sample = FAILED",
            "sample=0\nSAMPLE=0",
            "sample = 0\nextra=0",
            "sample=0 garbage",
        ):
            with self.assertRaises(ValueError):
                measurements("charge=0\n" + raw, names)
        for bad in (
            DECK.replace("charge INTEG", "SAMPLE INTEG"),
            DECK + ".step temp list 10 20",
            DECK.replace("AT=15n", "AT=15n DEFAULT_VAL=0"),
        ):
            with self.assertRaises(ValueError):
                expected_names(bad)


class Sweep(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.deck = self.root / "source.spice"
        self.deck.write_text(DECK)
        self.out = self.root / "private"

    def replay(self, mode, *extra):
        exe = self.root / mode
        if mode == "real":
            exe = Path(shutil.which("Xyce"))
        else:
            exe.write_text(STUB)
            exe.chmod(0o700)
        args = [
            str(self.deck),
            "--out",
            str(self.out),
            "--xyce",
            str(exe),
            "--ranks",
            "1",
            "--solvers",
            "klu",
            "--repeat",
            "1",
            *extra,
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(args)
        self.assertEqual(self.deck.read_text(), DECK)
        return code, json.loads((self.out / "summary.json").read_text())

    def test_repeated(self):
        rc, report = self.replay("standard", "--repeat", "2")
        self.assertEqual(rc, 0)
        self.assertEqual(
            [r["requested"] for r in report["runs"]],
            ["original", "klu", "klu", "original"],
        )
        self.assertEqual(
            report["runs"][1]["command"][-3:], ["-linsolv", "KLU", "input.cir"]
        )
        self.assertTrue(report["translated_temp"])
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.replay("standard")

    def test_omitted(self):
        rc, report = self.replay("omitted")
        self.assertEqual(rc, 1)
        self.assertEqual(report["runs"][0]["status"], "invalid")

    def test_difference(self):
        rc, report = self.replay("differ")
        self.assertEqual(rc, 1)
        self.assertEqual(report["runs"][1]["different"], 1)
        self.assertNotIn("klu-1", report["matching_median_wall_s"])

    def test_timeout(self):
        rc, report = self.replay("timeout", "--timeout", "0.1")
        self.assertEqual(rc, 1)
        self.assertEqual(report["runs"][0]["status"], "timeout")

    def test_no_reference(self):
        rc, report = self.replay("failed")
        self.assertEqual(rc, 1)
        self.assertEqual(report["runs"][1]["status"], "unverified")
        self.assertFalse(report["matching_median_wall_s"])

    def test_no_plugin_use(self):
        rc, report = self.replay("ignored", "--plugin", str(self.deck))
        self.assertEqual(rc, 1)
        self.assertEqual(report["runs"][-1]["error"], "plugin use not confirmed")

    @unittest.skipUnless(shutil.which("Xyce"), "Xyce unavailable")
    def test_real(self):
        rc, report = self.replay("real")
        self.assertEqual(rc, 0)
        self.assertEqual(report["runs"][1]["stats"]["processors"], 1)
