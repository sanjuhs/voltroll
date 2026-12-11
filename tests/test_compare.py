import json

import pytest

from voltroll.compare import compare


def receipt(
    root,
    *,
    value=0.25,
    task="example",
    passed=True,
    cache="off",
    rc=0,
    stage=False,
    case="sim_tt",
    seq="12341234",
):
    directory = root / f"t1_p0_{seq}" / case
    directory.mkdir(parents=True)
    config = {"engine": "ngspice", "grader_sha256": "e" * 64}
    result = {"task_id": task, "passed": passed, "voltroll": config}
    (root / "result.json").write_text(json.dumps(result))
    records = [
        {"stage": "start", **config},
        {"stage": "ngspice", "start_s": 2, "wall_s": 3, "rc": rc},
        {
            "stage": "simulation",
            "dc": False,
            "cache": cache,
            "rc": rc,
            "start_s": 1,
            "wall_s": 5,
        },
        {"stage": "grade", "passed": passed, "wall_s": 7},
    ]
    pex = directory / "layout.spice"
    pex.write_text("R1 a 0 300\n")
    deck = f'* fixture\n.lib "/example.lib" tt\n.include "{pex}"\n.tran 1p 8p\n.meas tran probe find v(a) at=6p\n.end\n'
    if stage:
        (directory / "original.cir").write_text(deck)
        deck = deck.replace("example.lib", "slim.lib")
        records.insert(1, {"stage": "ngspice", "start_s": 1, "wall_s": 0.2, "rc": 0})
        records.insert(
            2, {"stage": "model_bins", "start_s": 1, "wall_s": 0.3, "selected": True}
        )
    (directory / "tb.spice").write_text(deck)
    (directory / "values.json").write_text(json.dumps({"probe": value}))
    (directory / "solver.log").write_text(
        f"Using KLU as Direct Linear Solver\nNo. of Data Rows : 8\nprobe = {value}\n"
    )
    (root / "timings.jsonl").write_text("\n".join(map(json.dumps, records)))
    return root


def test_compare_equal(tmp_path):
    report = compare(
        receipt(tmp_path / "a", cache="miss"),
        receipt(tmp_path / "b", seq="aaa12345", stage=True),
    )
    assert report["equal"] and report["measurements"] == 1
    assert report["trial"]["elapsed_s"] == 7
    assert report["trial"]["simulation_wall_sum_s"] == 5
    assert report["trial"]["ngspice_wall_sum_s"] == 3.2
    assert report["trial"]["ngspice_calls"] == 2
    assert "probe" not in json.dumps(report)


def test_exact_numeric(tmp_path):
    report = compare(
        receipt(tmp_path / "a"), receipt(tmp_path / "b", value=0.25000000001)
    )
    assert not report["equal"] and report["different"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": "other"},
        {"cache": "hit"},
        {"rc": 1},
        {"case": "sim_ss"},
        {"passed": False},
        {"value": float("nan")},
        {"value": float("inf")},
        {"value": True},
    ],
)
def test_reject_bad_receipts(kwargs, tmp_path):
    with pytest.raises(ValueError):
        compare(receipt(tmp_path / "a"), receipt(tmp_path / "b", **kwargs))


@pytest.mark.parametrize(
    ("name", "suffix"),
    [
        ("solver.log", "aborted\n"),
        ("solver.log", "probe = 0.25\n"),
        ("layout.spice", "C2 a 0 2f\n"),
        ("tb.spice", ".meas tran absent find v(a) at=1p\n"),
        ("values.json", "{}"),
    ],
)
def test_deck_and_log_checks(tmp_path, name, suffix):
    a = receipt(tmp_path / "a")
    b = receipt(tmp_path / "b")
    with next(b.rglob(name)).open("a") as f:
        f.write(suffix)
    with pytest.raises(ValueError):
        compare(a, b)


def test_sram_sweep(tmp_path):
    import shutil
    import subprocess

    from voltroll.compare import _sweep

    exe = shutil.which("ngspice")
    if not exe or "KLU" not in subprocess.check_output(
        [exe, "--version"], text=True, stderr=subprocess.STDOUT
    ):
        pytest.skip("requires ngspice KLU")
    text = "Sweep\n.option klu\nVq q 0 0\nRq q 0 1000\n.dc Vq 0 1.6000 0.002\n.print dc i(Vq)\n.end\n"
    path = tmp_path / "solver.log"
    log = subprocess.check_output([exe, "-n", "-b"], text=True, input=text)
    path.write_text(log)
    points = _sweep(tmp_path, text)
    assert len(points) == 801 and float(points[800][1]) == -0.0016
    path.write_text(log.replace("1.600000e+00", "1.500000e+00"))
    with pytest.raises(ValueError):
        _sweep(tmp_path, text)
