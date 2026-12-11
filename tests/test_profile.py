import pytest

from voltroll import profile

LOG = """Using KLU as Direct Linear Solver
Circuit Equations = 12
Circuit total non-zeroes = 29
Accepted timepoints = 21
Rejected timepoints = 0
Transient iterations = 49
Transient analysis time = 0.173
Transient load time = 1.2e-2
Transient factor time = 0.081
Transient solve time = 0.021
ngspice-47 done
"""


def test_stats():
    usage = profile.stats(LOG)
    assert usage["load_s"] == 0.012 and usage["iterations"] == 49
    for bad in (
        LOG + LOG,
        LOG + "aborted",
        LOG.replace("0.081", "nan"),
        LOG.replace("= 21", "= 0"),
        LOG.replace("47 done", "46 done"),
    ):
        with pytest.raises(ValueError):
            profile.stats(bad)


@pytest.mark.parametrize("failure", ["none", "raw", "values", "pex"])
def test_profile_pair_order_and_comparison(monkeypatch, tmp_path, failure):
    pex = tmp_path / "dut.sp"
    pex.write_text("sample")
    deck = tmp_path / "deck.sp"
    code = f'* test\n.include "{pex}"\n.tran 1p 10p\n.meas tran y find v(out) at=9p\n.end\n'
    deck.write_text(code)
    calls = []

    def run(text, folder, timeout):
        calls.append(folder.name)
        assert text == (code if "stock" in folder.name else "staged")
        if failure == "pex":
            pex.write_text("changed")
        value = float(failure == "values" and len(calls) == 2)
        bad = failure == "raw" and len(calls) == 3
        return {"wall_s": len(calls)}, {"waveform_sha256": str(bad)}, {"y": value}

    monkeypatch.setattr(profile, "_trial", run)
    monkeypatch.setattr(profile, "specialize", lambda *_: "staged")
    out = tmp_path / "run"
    if failure != "none":
        with pytest.raises(ValueError):
            profile.profile(deck, out, pairs=2)
        assert not (out / "verified.json").exists()
    else:
        report = profile.profile(deck, out, pairs=2)
        assert calls == ["0-stock", "0-selected", "1-selected", "1-stock"]
        assert report["median_wall_s"] == {"stock": 2.5, "selected": 2.5}
        assert (out / "verified.cir").read_text() == "staged"
