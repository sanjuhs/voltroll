import struct

import pytest

from voltroll import bins

DECK = """tiny transient
.lib "/models/sky130.lib.spice" tt
X0 a b c d sky130_fd_pr__nfet_01v8 w=1 l=0.15
X1 a b c d sky130_fd_pr__pfet_01v8 w=1 l=0.15
.tran 1p 3p
.meas tran sample find v(a) at=1p
.end
"""


def test_oracle_requires_one_bin_per_device():
    dev, names = bins.inspect_deck(DECK)
    assert names == {"sample"}
    log = "model x0:nshort_model.32 x1:pshort_model.48"
    assert bins._bins(log, dev) == {"x0": "nshort_model.32", "x1": "pshort_model.48"}
    for bad in (
        log + " " + log,
        log.replace("x1:", "x2:"),
        log.replace("pshort", "nshort"),
        "",
    ):
        with pytest.raises(ValueError):
            bins._bins(bad, dev)


@pytest.mark.parametrize(
    "bad",
    [
        ".include a",
        ".control",
        ".lib a tt",
        "X0 a b c d sky130_fd_pr__nfet_01v8",
        "X2 a b c d sky130_fd_pr__nfet_01v8_lvt",
        "M2 a b c d nmos",
        ".tran 1p 2p",
    ],
)
def test_reject_out_of_scope(bad):
    with pytest.raises(ValueError):
        bins.inspect_deck(DECK.replace(".end", bad + "\n.end"))


def test_binary_finite_all_samples(tmp_path):
    path = tmp_path / "probe.raw"
    header = b"Title: probe\nPlotname: Transient Analysis\nFlags: real\nNo. Variables: 2\nNo. Points: 1\nVariables:\nBinary:\n"

    def read(value):
        path.write_bytes(header + struct.pack("dd", 0, value))
        return bins._raw(path)

    assert read(0.1)["waveform_sha256"] != read(0.2)["waveform_sha256"]
    with pytest.raises(ValueError):
        read(float("nan"))
    path.write_bytes(header)
    with pytest.raises(ValueError):
        bins._raw(path)


def test_different_waveform_never_verified(tmp_path, monkeypatch):
    pdk = tmp_path / "library"
    pdk.write_bytes(b"stub")
    deck = tmp_path / "test.cir"
    deck.write_text(DECK.replace("/models/sky130.lib.spice", str(pdk)))
    monkeypatch.setattr(bins, "_SHA", bins.hashlib.sha256(b"stub").hexdigest())
    monkeypatch.setattr(bins, "_stage", lambda *args: None)
    monkeypatch.setattr(
        bins, "_run", lambda path, *args: (0, {}, {}, {"waveform_sha256": path.name})
    )
    out = tmp_path / "result"
    with pytest.raises(RuntimeError):
        bins.verify(deck, out)
    assert not (out / "verified.cir").exists()
    assert not (out / "verified.json").exists()
