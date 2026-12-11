import unittest

import numpy as np

from voltroll.antenna import EXCEEDS, MERGED, NO_GATE, WITHIN, CUDAQuery, cpu, prepare


def oracle(gate, conductor, limits, edges):
    """Independent graph traversal and arbitrary-precision integer sums."""
    totals = np.zeros_like(conductor)
    areas = np.zeros_like(conductor)
    status = np.full(conductor.shape, MERGED, dtype=np.uint8)
    for stage, row in enumerate(conductor):
        todo = set(range(len(gate)))
        while todo:
            component = {todo.pop()}
            while True:
                old_size = len(component)
                for start, i, j in edges:
                    if start <= stage and (i in component or j in component):
                        component.update((i, j))
                if len(component) == old_size:
                    break
            todo.difference_update(component)
            target = min(component)
            total = sum(int(gate[k]) for k in component)
            area = sum(int(row[k]) for k in component)
            totals[stage, target] = total
            areas[stage, target] = area
            num, den = map(int, limits[stage])
            status[stage, target] = (
                NO_GATE
                if not total
                else (EXCEEDS if area * den > total * num else WITHIN)
            )
    return totals, areas, status


class Antenna(unittest.TestCase):
    def test_boundary(self):
        plan = prepare([0, 2, 2, 2**53], [[2, 3, 4, 3 * 2**52 + 1]], [[3, 2]])
        np.testing.assert_array_equal(
            cpu(plan).status, [[NO_GATE, WITHIN, EXCEEDS, EXCEEDS]]
        )

    def test_merge_all_once(self):
        plan = prepare(
            [0, 4, 2],
            [[100, 8, 4], [8, 4, 0], [13, 0, 0]],
            [[2, 1]] * 3,
            [(1, 2, 0), (1, 2, 1), (1, 1, 0), (1, 1, 0)],
        )
        result = cpu(plan)
        np.testing.assert_array_equal(
            result.status,
            [
                [NO_GATE, WITHIN, WITHIN],
                [WITHIN, MERGED, MERGED],
                [EXCEEDS, MERGED, MERGED],
            ],
        )
        np.testing.assert_array_equal(result.conductor[1], [12, 0, 0])
        np.testing.assert_array_equal(result.gate[1], [6, 0, 0])

    def test_graph(self):
        rng = np.random.default_rng(47)
        for n in (1, 4, 17, 23):
            for _ in range(10):
                gate = rng.integers(0, 7, n)
                area = rng.integers(0, 30, (4, n))
                limits = rng.integers(1, 9, (4, 2))
                edges = rng.integers(0, n, (2 * n, 3))
                edges[:, 0] = rng.integers(0, 4, len(edges))
                expected = oracle(gate, area, limits, edges)
                for actual, wanted in zip(
                    cpu(prepare(gate, area, limits, edges)), expected
                ):
                    np.testing.assert_array_equal(actual, wanted)

    def test_invalid(self):
        good = ([1], [[2]], [[3, 1]], [])
        for i, wrong in enumerate(
            [
                [[], [[1]], [1.0], [-1], [True], [2**63]],
                [[1], [[-1]], [[2, 2]], [[2**63]], [[2**62]]],
                [[[0, 1]], [[1, -1]], [[3]], [[1, 0]], [[3, 2**62]]],
                [[(1, 0, 0)], [(0, 1, 0)], [(-1, 0, 0)], [[0]], [[0.1, 0, 0]]],
            ]
        ):
            for item in wrong:
                params = list(good)
                params[i] = item
                if i == 1 and item == [[2**62]]:
                    params[2] = [[1, 2]]
                with self.subTest(i=i, item=item), self.assertRaises(ValueError):
                    prepare(*params)
        with self.assertRaises(ValueError):
            prepare([2**62, 2**62], [[0, 1]], [[1, 1]])

    def test_snapshot(self):
        g = np.array([1])
        plan = prepare(g, [[1]], [[1, 1]])
        g[0] = 0
        self.assertEqual(cpu(plan).status[0, 0], WITHIN)
        with self.assertRaises(ValueError):
            plan.gate[0] = 2

    def test_cuda(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("CuPy unavailable")
        try:
            devices = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError:
            self.skipTest("CUDA runtime unavailable")
        if not devices:
            self.skipTest("No CUDA device")
        for edges in (None, [[0, 1, 0], [1, 2, 1]]):
            plan = prepare([1, 0, 2], [[1, 3, 4], [0, 2, 4]], [[2, 1], [2, 1]], edges)
            query = CUDAQuery(plan)
            for _ in range(2):
                for result, expected in zip(query.run(), cpu(plan)):
                    np.testing.assert_array_equal(result, expected)
