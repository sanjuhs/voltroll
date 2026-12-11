import io
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from voltroll.cache import Cache, deck_key, gds_key, physical_key, slots
from voltroll.cli import Replay, checked_values, grade, main, parser


def fixture(tmp_path, engine="ngspice"):
    pex = tmp_path / "a.sp"
    lib = tmp_path / "lib"
    pex.write_text(".subckt a in out\nR1 in out 1\n.ends a\n")
    lib.write_text("* only a placeholder for a mock solver")
    tb = tmp_path / "tb.spice"
    tb.write_text(
        f'* test\n.lib "{lib}" tt\n.include "{pex}"\n.temp 125\n.tran 1p 5p\n.meas tran x FIND v(out) AT=3p\n.end'
    )
    args = parser().parse_args(
        [
            "grade",
            "--task-id",
            "toy",
            "--work-dir",
            str(tmp_path / "grade"),
            "--submission-dir",
            str(tmp_path),
            "--engine",
            engine,
            "--cache",
            str(tmp_path / "cache"),
            "--runtime-id",
            "a" * 64,
            "--slots",
            "2",
            "--slot-dir",
            str(tmp_path / "slots"),
        ]
    )
    calls = []

    def compute(tb_path, work_dir, timeout):
        calls.append(timeout)
        assert (
            ".temp" not in tb_path.read_text()
            if engine == "xyce"
            else ".temp 125" in tb_path.read_text()
        )
        if engine == "xyce":
            Path(str(tb_path) + ".mt0").write_text("X = 1.8\n")
        return 0, "x = 1.8\nEnd of Xyce(TM) Simulation\nsensitive data"

    fake = SimpleNamespace(
        __file__=__file__,
        _parse_measures=lambda text: {"x": 1.8},
        _run_ngspice=compute,
        _run_basic_physical_checks=None,
    )
    return Replay(fake, args, io.StringIO()), calls, tb, pex, lib


@pytest.mark.parametrize("engine", ["ngspice", "xyce"])
def test_hit_and_invalidation(tmp_path, engine):
    replay, calls, tb, pex, lib = fixture(tmp_path, engine)

    def sim(t=100):
        return replay.run_solver(tb, tmp_path, t)

    a = sim()
    assert sim() == a and a[0] == 0 and calls == [100]
    assert "sensitive" not in replay.stream.getvalue()
    pex.write_text(pex.read_text().replace("out 1", "out 2"))
    sim()
    lib.write_text("new PDK")
    sim()
    sim(99)
    assert calls == [100, 100, 100, 99]
    assert deck_key(tb.read_text().replace(".tran", ".dc"), 1) is None
    pex.write_text('.include "extra.sp"')
    assert deck_key(tb.read_text(), 1) is None


@pytest.mark.parametrize(
    "value", ["", "x = NaN", "x = inf", "x = 0\nx = 0", "x = 0 failed", "x = F"]
)
def test_bad_measurement(tmp_path, value):
    replay, _, tb, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError):
        checked_values(tb.read_text(), value)
    replay.simulate = lambda *a: (0, value)
    assert replay.run_solver(tb, tmp_path, 1)[0] != 0
    assert not list(replay.cache.root.glob("*.json"))


def test_coalesce_corruption_and_worker_key(tmp_path):
    c = Cache(tmp_path, "0" * 64, {"t": 1})
    updated = Cache(tmp_path, "1" * 64, {"t": 1})
    assert updated.root != c.root
    with pytest.raises(ValueError):
        Cache(tmp_path, "unversioned", {})
    calls = []

    def work():
        time.sleep(0.05)
        calls.append(1)
        return {"ok": True}

    def run(i):
        return c.run("deck", ["fixed"], work, lambda data: data["ok"])[1]

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(run, range(8))).count("miss") == 1
    assert len(calls) == 1
    path = next(c.root.glob("*.json"))
    packet = json.loads(path.read_text())
    packet["data"]["ok"] = False
    path.write_text(json.dumps(packet))
    assert run(1) == "miss" and len(calls) == 2


def test_physical_and_slots(tmp_path):
    replay, _, _, sp, _ = fixture(tmp_path)
    gds = tmp_path / "layout.gds"

    # A minimal GDSII record envelope for timestamp normalization.
    def data(n):
        return b"\0\6\0\2\0\1\0\x1c\1\2" + bytes([n]) * 24 + b"\0\4\4\0"

    gds.write_bytes(data(1))
    assert gds_key(data(1)) == gds_key(data(2))
    assert gds_key(data(1)[:-3]) != gds_key(data(2)[:-3])
    calls = []

    def phys(g, s, top, ports, d, t):
        calls.append(top)
        (d / "pex").mkdir(parents=True)
        output = d / "pex" / (top + "_rc_pex.spice")
        output.write_text("* extracted")
        return {
            "pex_path": str(output),
            "drc_clean": True,
            "lvs_clean": True,
            "antenna_violations": 0,
            "antenna_error": None,
            "pex_error": None,
            "pex_ports": ports,
        }

    replay.physical = phys
    a = replay.run_physical(gds, sp, "a", ["a"], tmp_path / "p1")
    gds.write_bytes(data(2))
    b = replay.run_physical(gds, sp, "a", ["a"], tmp_path / "p2")
    assert calls == ["a"] and b["pex_path"] != a["pex_path"]
    assert Path(b["pex_path"]).read_text() == "* extracted"
    sp.write_text('.include "unknown"')
    assert physical_key(gds, sp, "a", ["a"], 180) is None
    seen = []
    guard = threading.Lock()

    def acquire(i):
        with slots(tmp_path / "pool", 2) as idx:
            with guard:
                assert idx not in seen
                seen.append(idx)
            time.sleep(0.02)
            with guard:
                seen.remove(idx)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(acquire, range(6)))


def test_no_parasitic_bypass(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUE_V3_SKIP_EXTRESIST", "1")
    with pytest.raises(ValueError, match="resistance"):
        main(
            [
                "grade",
                "--task-id",
                "id",
                "--work-dir",
                str(tmp_path / "run"),
                "--submission-dir",
                str(tmp_path),
            ]
        )


@pytest.mark.parametrize("dc", [True, False])
@pytest.mark.parametrize(
    ("rc", "marker"),
    [
        (7, "solver exited"),
        (0, "run simulation(s) aborted"),
        (0, "Simulation aborted"),
        (0, "tran: Timestep too small"),
        (0, "Time step too small near step number: 23"),
        (0, "Fatal Error: failed"),
        (0, "Error: DC analysis failed"),
    ],
)
def test_bad_run_even_with_complete_measures(tmp_path, dc, rc, marker):
    replay, _, tb, _, _ = fixture(tmp_path)
    if dc:
        tb.write_text("* sweep\n.dc Vq 0 1.8 0.002\n.print dc i(Vq)\n.end")
    replay.simulate = lambda *args: (rc, "x = 1.8\n" + marker)
    code, _ = replay.run_solver(tb, tmp_path, 1)
    assert code == (rc or -5)
    assert not (tmp_path / "values.json").exists()
    assert not list(replay.cache.root.glob("*.json"))


def test_recovered_steps_allowed(tmp_path):
    replay, _, tb, _, _ = fixture(tmp_path, "xyce")
    compute = replay.simulate

    def recovered(*args):
        rc, output = compute(*args)
        return rc, output + "\nNumber Failed Steps Attempted: 2\n"

    replay.simulate = recovered
    assert replay.run_solver(tb, tmp_path, 1)[0] == 0


@pytest.mark.parametrize("accepted", [0, 2])
def test_plugin_and_bin_receipt(tmp_path, monkeypatch, capsys, accepted):
    replay, _, tb, _, _ = fixture(tmp_path)
    v3, args = replay.v3, replay.args
    args.cache = None
    args.model_bins = True
    args.plugin = tmp_path / "example.so"
    args.plugin.touch()
    v3.SPICE_ENGINE = args.engine

    def fake_solver(*_args):
        return (
            0,
            f"x = 1.8\nvoltroll_linear accepted={accepted} fallback=3 rejected=1\n",
        )

    def fake_grade(_task, _submission, directory):
        for name in ("slim", "stock"):
            path = directory / name
            path.mkdir()
            deck = path / "input.cir"
            deck.write_text(tb.read_text())
            assert v3._run_ngspice(deck, path, 1)[0] == 0
        return {"passed": True}

    def fake_bins(text, folder):
        if folder.parent.name == "stock":
            raise ValueError("ineligible geometry")
        return text

    v3._run_ngspice = fake_solver
    v3.grade_true_v3_submission = fake_grade
    monkeypatch.setitem(sys.modules, "grader", SimpleNamespace(true_v3=v3))
    monkeypatch.setattr("voltroll.specialize.specialize", fake_bins)
    result = args.work_dir / "result.json"
    if accepted:
        assert grade(args) == 0
        receipt = json.loads(result.read_text())["voltroll"]
        assert receipt["model_bins_selected"] == receipt["model_bins_bypassed"] == 1
        assert receipt["accepted"] == 2 * accepted
        assert receipt["fallback"] == 6
        assert receipt["rejected"] == 2
    else:
        with pytest.raises(RuntimeError, match="no plugin solve accepted"):
            grade(args)
        assert not result.exists()
        assert not capsys.readouterr().out
        log = (args.work_dir / "timings.jsonl").read_text()
        assert json.loads(log.splitlines()[-1])["stage"] == "plugin_unused"
