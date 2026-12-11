import json

import pytest
from test_compare import receipt
from test_replay import fixture

from voltroll import profile
from voltroll.cli import grade
from voltroll.compare import compare
from voltroll.pivot import with_pivot

OPT = ".option klu method=gear reltol=2e-3 abstol=1e-12 vntol=1e-6"
DECK = f"* test\n{OPT}\n.tran 1p 5p\n.end\n"


def test_exact_transform():
    source = DECK.replace("klu", "KLU")
    assert with_pivot(source) == source.replace("KLU", "KLU pivrel=0.1")
    with pytest.raises(ValueError):
        with_pivot(with_pivot(source))


@pytest.mark.parametrize(
    "bad",
    [
        DECK.replace("klu", "sparse"),
        DECK.replace("gear", "trap"),
        DECK.replace(".tran", ".dc"),
        DECK.replace(OPT, ""),
        DECK.replace(OPT, OPT + "\n" + OPT),
        DECK.replace(".end", ".control\n.end"),
        DECK.replace(".end", "+ pivrel=0.9\n.end"),
    ],
)
def test_refuse(bad):
    with pytest.raises(ValueError):
        with_pivot(bad)


@pytest.mark.parametrize("eligible", [True, False])
def test_replay(tmp_path, eligible):
    replay, calls, tb, _pex, _lib = fixture(tmp_path)
    replay.cache = None
    replay.args.klu_pivot = True
    original = tb.read_text()
    if eligible:
        original = original.replace(".tran", OPT + "\n.tran")
    tb.write_text(original)
    assert replay.run_solver(tb, tmp_path, 30)[0] == 0
    assert calls == [30]
    assert replay.totals["pivot_applied"] == int(eligible)
    assert replay.totals["pivot_bypassed"] == int(not eligible)
    if eligible:
        assert (tmp_path / "before-pivot.cir").read_text() == original
        assert tb.read_text() == with_pivot(original)
    else:
        assert tb.read_text() == original


def test_replay_fresh_ngspice_only(tmp_path):
    replay, *_ = fixture(tmp_path)
    args = replay.args
    args.klu_pivot = True
    with pytest.raises(ValueError, match="fresh ngspice"):
        grade(args)
    args.cache = None
    args.engine = "xyce"
    with pytest.raises(ValueError, match="fresh ngspice"):
        grade(args)


def test_compare_preserves_stimulus(tmp_path):
    a = receipt(tmp_path / "base")
    b = receipt(tmp_path / "trial", stage=True)
    for root in [a, b]:
        for path in [*root.rglob("tb.spice"), *root.rglob("original.cir")]:
            path.write_text(path.read_text().replace(".tran", OPT + "\n.tran"))
    tb = next(b.rglob("tb.spice"))
    before = tb.read_text()
    tb.with_name("before-pivot.cir").write_text(before)
    tb.write_text(with_pivot(before))
    with pytest.raises(ValueError):
        compare(a, b)
    f = b / "result.json"
    result = json.loads(f.read_text())
    result["voltroll"].update(klu_pivot=True, pivot_applied=1)
    f.write_text(json.dumps(result))
    t = b / "timings.jsonl"
    events = list(map(json.loads, t.read_text().splitlines()))
    events[0].update(klu_pivot=True)
    events[-1].update(pivot_applied=1)
    events.insert(
        3, {"stage": "klu_pivot", "applied": True, "start_s": 1, "wall_s": 0.1}
    )
    t.write_text("\n".join(map(json.dumps, events)))
    assert compare(a, b)["equal"]
    tb.write_text(tb.read_text().replace("1p", "2p"))
    with pytest.raises(ValueError):
        compare(a, b)


def test_profile_both_arms(tmp_path, monkeypatch):
    pex = tmp_path / "pex"
    pex.write_text("R1 a b 1")
    deck = tmp_path / "deck"
    deck.write_text(
        DECK.replace(".tran", f'.include "{pex}"\n.tran').replace(
            ".end", ".meas tran a FIND v(x) AT=2p\n.end"
        )
    )
    inputs = []

    def fake(t, path, timeout):
        inputs.append(t)
        return {"wall_s": 1}, {"points": 2}, {"a": 1}

    def select(t, folder):
        assert "pivrel" not in t
        return t

    monkeypatch.setattr(profile, "specialize", select)
    monkeypatch.setattr(profile, "_trial", fake)
    rec = profile.profile(deck, tmp_path / "out", klu_pivot=True)
    assert rec["klu_pivot"]
    assert inputs == [with_pivot(deck.read_text())] * 2
    assert "pivrel" not in deck.read_text()
