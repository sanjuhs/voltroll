import json

import pytest

from voltroll.passivity import audit, main


def netlist(parts):
    return f".subckt toy a b vdd\n{parts}\n.ends toy\n"


def test_witness():
    r = audit(netlist("C1 a b -3f\nC2 b 0 4f\nC3 A 0 1f"))
    assert r["negative_diagonals"] == 1
    assert r["most_negative_diagonal_f"] == pytest.approx(-2e-15, abs=1e-28)


def test_fixed_rails():
    s = netlist("C1 0 vdd -20f\nC2 a b 4f")
    assert audit(s)["negative_diagonals"] == 1
    assert audit(s, ["VDD"])["result"] == "inconclusive"
    with pytest.raises(ValueError):
        audit(s, ["x"])


def test_not_a_psd_test():
    # Matrix [[1,2],[2,1]] has positive diagonals but negative eigenvalue.
    s = netlist("C1 0 a 3f\nC2 0 b 3f\nC3 a b -2f")
    assert audit(s)["result"] == "inconclusive"
    assert (
        audit(netlist("C1 a b -1.1f\nC2 b a 1f\nC3 b a 0.1f"))["negative_diagonals"]
        == 0
    )


@pytest.mark.parametrize(
    "parts,rc",
    [
        ("R1 a b 1", 2),
        ("C1 a b 1p", 0),
        ("C1 a b -1p", 1),
    ],
)
def test_cli(tmp_path, capsys, parts, rc):
    p = tmp_path / "c.sp"
    p.write_text(netlist(parts))
    assert main([str(p), "--fixed", "vdd"]) == rc
    assert json.loads(capsys.readouterr().out)["capacitors"] == int(
        parts.startswith("C")
    )
