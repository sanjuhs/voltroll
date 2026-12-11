"""True pair-count comparisons use disjoint KLayout fixtures with one facing edge pair."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from voltroll.geometry import CUDAQuery, cpu_query, load_layout, main

db = pytest.importorskip("klayout.db")
_bench = importlib.util.spec_from_file_location(
    "bench_geometry",
    Path(__file__).resolve().parents[1] / "scripts" / "bench_geometry.py",
)
bench = importlib.util.module_from_spec(_bench)
_bench.loader.exec_module(bench)


@pytest.fixture(scope="module")
def cuda():
    if os.getenv("VOLTROLL_TEST_CUDA") != "1":
        cp = pytest.importorskip("cupy")
        try:
            if cp.cuda.runtime.getDeviceCount() < 1:
                pytest.skip("No CUDA device")
        except cp.cuda.runtime.CUDARuntimeError as exc:
            pytest.skip(str(exc))
    return CUDAQuery()


def test_cuda_differential(cuda):
    for index, spacing in bench.random_cases():
        np.testing.assert_array_equal(
            cuda(index, spacing), bench.direct(index, spacing)
        )


def test_cpu_differential():
    for index, spacing in bench.random_cases():
        np.testing.assert_array_equal(
            cpu_query(index, spacing), bench.direct(index, spacing)
        )


@pytest.mark.parametrize("seed", range(8))
def test_hierarchical_gds_against_klayout(tmp_path, seed):
    """Use rotations, mirrors, translations, and random exact-threshold contacts."""
    boxes, gaps = bench.pairs(seed + 2, 17 - seed, seed)
    layout = db.Layout()
    top = layout.create_cell("TOP")
    child = layout.create_cell("CELL")
    layer = layout.layer(68, 20)
    for box in boxes.tolist():
        child.shapes(layer).insert(db.Box(*box))
    orient = db.Trans(seed % 4, seed >= 4, -300, 600)
    top.insert(db.CellInstArray(child.cell_index(), orient))
    region = db.Region(top.begin_shapes_rec(layer))
    file = tmp_path / "sample.gds"
    layout.write(str(file))
    index, _, _ = load_layout(file, (68, 20))
    assert len(index.boxes) == len(boxes)
    for spacing in (1, 2, 11, 19, 27, 40, 41):
        result = cpu_query(index, spacing)
        np.testing.assert_array_equal(result, bench.direct(index, spacing))
        measured = region.isolated_check(spacing).size()
        assert measured == int(result[:, 0].sum()) == int((gaps < spacing).sum())


def test_cuda_file_batch(cuda, tmp_path, capsys):
    boxes, gaps = bench.pairs(19, 31, 17)
    layout = db.Layout()
    shapes = layout.create_cell("PAIR").shapes(layout.layer(68, 20))
    for box in boxes.tolist():
        shapes.insert(db.Box(*box))
    gds = tmp_path / "example.gds"
    layout.write(str(gds))
    main(
        [
            str(gds),
            str(gds),
            "--backend",
            "cuda",
            "--verify",
            "--spacing-dbu",
            "14",
            "--examples",
            "0",
            "--layer",
            "68/20",
        ]
    )
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(reports) == 2
    for row in reports:
        assert row["advisory_only"]
        assert row["backend"] == "cuda"
        assert row["candidate_rectangle_pairs"] == int((gaps < 14).sum())
        assert row["device"] == cuda.name


def test_benchmark_fails_on_wrong_witness_even_if_count_matches():
    def wrong(index, gap):
        result = cpu_query(index, gap)
        result[:, 1] = -1
        return result

    with pytest.raises(AssertionError):
        bench.benchmark(wrong, 7, 13, 11, 365)
