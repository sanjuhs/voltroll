import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Geometry tests require NumPy")

from voltroll.geometry import Index, OpenCLQuery, cpu_query, load_layout, main


def oracle(index, gap):
    """All-pairs scalar reference using unbounded Python integer arithmetic."""
    boxes = index.boxes.tolist()
    pairs = []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        js = []
        for j in range(i + 1, len(boxes)):
            if index.owner[i] == index.owner[j]:
                continue
            a, b, c, d = boxes[j]
            dx = max(x0 - c, a - x1, 0)
            dy = max(y0 - d, b - y1, 0)
            if dx * dx + dy * dy < gap * gap:
                js.append(j)
        pairs.append([len(js), min(js, default=len(boxes))])
    return np.asarray(pairs)


def cases():
    yield Index.build([(-5, -4, 0, 0), (3, 4, 8, 9)], [0, 1]), 5
    yield Index.build([(-5, -4, 0, 0), (3, 4, 8, 9)], [0, 1]), 6
    lo, hi = -(2**31), 2**31 - 1
    yield (
        Index.build(
            [
                (lo, lo, lo + 1, lo + 1),
                (hi - 1, hi - 1, hi, hi),
                (0, 0, hi, hi),
                (lo, 0, -1, 1),
            ],
            [0, 1, 2, 3],
        ),
        hi,
    )
    rng = np.random.default_rng(4342)
    for n in [1, 15, 16, 17, 33, 96, 301]:
        corner = rng.integers(-100, 100, (n, 2))
        rects = np.c_[corner, corner + rng.integers(1, 10, (n, 2))]
        rects[0] = (-1000, 0, 1000, 1)
        yield Index.build(rects, rng.integers(0, 5, n)), 13


class TestGeometry(unittest.TestCase):
    def test_cpu(self):
        for index, gap in cases():
            np.testing.assert_array_equal(cpu_query(index, gap), oracle(index, gap))

    def test_invalid(self):
        for box in [(0, 0, 0, 1), (0, 0, 2**31, 1), (0, 0.5, 1, 2)]:
            with self.assertRaises(ValueError):
                Index.build([box], [1])
        index = Index.build([(0, 0, 1, 2)], [0])
        for gap in [0, -1, 2**31, 0.1, True]:
            with self.assertRaises(ValueError):
                cpu_query(index, gap)

    def test_kernel(self):
        backend = os.getenv("VOLTROLL_TEST_OPENCL")
        if not backend:
            if importlib.util.find_spec("pyopencl") is None:
                self.skipTest("PyOpenCL unavailable")
            import pyopencl as cl

            try:
                devices = [d for p in cl.get_platforms() for d in p.get_devices()]
            except cl.Error as exc:
                self.skipTest(str(exc))
            if any(d.type & cl.device_type.CPU for d in devices):
                backend = "opencl-cpu"
            elif any(d.type & cl.device_type.GPU for d in devices):
                backend = "gpu"
            else:
                self.skipTest("An OpenCL CPU or GPU is required")
        query = OpenCLQuery(backend)
        for index, gap in cases():
            np.testing.assert_array_equal(query(index, gap), oracle(index, gap))


@unittest.skipUnless(importlib.util.find_spec("klayout"), "KLayout package required")
class TestGDS(unittest.TestCase):
    def test_recursive_merged_layer(self):
        from klayout import db

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "spacing.gds"
            layout = db.Layout()
            top = layout.create_cell("TOP")
            child = layout.create_cell("CHILD")
            layer = layout.layer(68, 20)
            child.shapes(layer).insert(db.Box(0, 0, 4, 10))
            child.shapes(layer).insert(db.Box(0, 9, 8, 10))
            top.insert(db.CellInstArray(child.cell_index(), db.Trans(-8, 100)))
            top.shapes(layer).insert(db.Box(2, 109, 4, 110))
            top.shapes(layout.layer(68, 16)).insert(db.Box(-10, 0, 10, 200))
            layout.write(str(file))
            index, name, dbu = load_layout(file, (68, 20))
            self.assertEqual(name, "TOP")
            self.assertAlmostEqual(dbu, 0.001)
            self.assertEqual(len(index.boxes), 3)
            self.assertEqual(len(np.unique(index.owner)), 2)
            self.assertEqual(cpu_query(index, 2)[:, 0].sum(), 0)
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                main([str(file), "--layer", "68/20", "--spacing-dbu", "3"])
            report = json.loads(stream.getvalue())
            self.assertTrue(report["advisory_only"])
            self.assertNotIn("passed", report)
            self.assertEqual(report["candidate_rectangle_pairs"], 1)
            self.assertEqual(len(report["examples_dbu"]), 1)
            with self.assertRaisesRegex(ValueError, "absent"):
                load_layout(file, (67, 20))
            with self.assertRaisesRegex(ValueError, "Unknown top"):
                load_layout(file, (68, 20), "MISSING")

    def test_non_manhattan(self):
        from klayout import db

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "triangle.gds"
            layout = db.Layout()
            top = layout.create_cell("TOP")
            pts = [db.Point(0, 0), db.Point(20, 1), db.Point(10, 20)]
            top.shapes(layout.layer(68, 20)).insert(db.Polygon(pts))
            layout.write(str(file))
            with self.assertRaisesRegex(ValueError, "Manhattan"):
                load_layout(file, (68, 20))
