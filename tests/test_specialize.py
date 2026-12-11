import os
import shutil
import subprocess
from pathlib import Path

import pytest

from voltroll.bins import _INIT, _raw
from voltroll.specialize import dimensions, specialize

PEX = """* example
.subckt inv d g v
X0 d g 0 0 sky130_fd_pr__nfet_01v8 w=1
+ l=0.15 ad=0.4 as=0.4
X1 d g v v sky130_fd_pr__pfet_01v8 W=2 L=0.15
X2 d g 0 0 sky130_fd_pr__nfet_01v8 w=1 l=0.15
C1 d 0 10f
.ends inv
"""


def bench(tmp_path, lib, corner="TT"):
    pex = tmp_path / "inv.sp"
    pex.write_text(PEX)
    return f"""* test
.lib "{lib}" {corner}
.temp 27
.option klu method=gear reltol=2e-3 abstol=1e-12 vntol=1e-6
.include "{pex}"
V1 v 0 1.8
V2 g 0 pulse(0 1.8 10p 10p 10p 100p 200p)
Xdut d g v inv
.tran 1p 80p
.meas tran sample FIND v(d) AT=60p
.end
"""


def test_distinct_geometries():
    assert dimensions(PEX) == [
        ("sky130_fd_pr__nfet_01v8", "1", "0.15"),
        ("sky130_fd_pr__pfet_01v8", "2", "0.15"),
    ]


@pytest.mark.parametrize(
    "replacement",
    [
        "",
        "w=0",
        "w=1 nf=2",
        "w=1 w=2",
        "w=1u",
        "w={width}",
        "w=1e999",
        "w=2\n.model z r",
        "w=1\nX3 d g sky130_fd_pr__cap_mim_m3_1",
    ],
)
def test_reject_unsupported_pex(replacement):
    with pytest.raises(ValueError):
        dimensions(PEX.replace("w=1", replacement))


@pytest.mark.parametrize(
    "directive",
    [
        ".OPTION scale=10",
        "   .option scale=10",
        ".INC pdk",
        ".control",
        "+ nf=2",
        "Xb x y foo",
    ],
)
def test_reject_extra_settings(tmp_path, directive):
    deck = bench(tmp_path, "/tmp/unused.lib").replace(".end", directive + "\n.end")
    with pytest.raises(ValueError):
        specialize(deck, tmp_path / "out")


def test_failed_probe(tmp_path, monkeypatch):
    monkeypatch.setattr("voltroll.specialize._stage", lambda *args: None)

    def fake(*args, **kwargs):
        return subprocess.CompletedProcess(
            [], 0, stdout="ngspice-47 done", stderr="Error: trouble"
        )

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ValueError, match="probe"):
        specialize(bench(tmp_path, "/tmp/unused.lib"), tmp_path / "out")


@pytest.mark.parametrize("corner", ["TT", "sS", "ff"])
def test_real_ngspice_bin_selection(tmp_path, corner):
    lib = (
        Path(os.environ.get("PDK_ROOT", ""))
        / "sky130A/libs.tech/combined/sky130.lib.spice"
    )
    if not lib.is_file() or not shutil.which("ngspice"):
        pytest.skip("requires ngspice 47 and a pinned local SKY130A PDK")
    deck = bench(tmp_path, lib.resolve(), corner)
    slim = specialize(deck, tmp_path / "out")
    assert slim.splitlines()[2:] == deck.splitlines()[2:]
    (tmp_path / ".spiceinit").write_text(_INIT)
    results = []
    for i, model in enumerate((deck, slim)):
        (tmp_path / "run.cir").write_text(
            model.replace(
                ".end", f".control\nrun\nwrite {i}.raw all\nquit\n.endc\n.end"
            )
        )
        proc = subprocess.run(
            ["ngspice", "-b", "run.cir"],
            cwd=tmp_path,
            check=True,
            timeout=60,
            capture_output=True,
            text=True,
            env=dict(os.environ, VOLTROLL_LINEAR=""),
        )
        assert "sample " in proc.stdout and "Error:" not in proc.stderr
        results.append(_raw(tmp_path / f"{i}.raw"))
    assert results[0] == results[1]
