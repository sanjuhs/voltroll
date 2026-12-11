"""Check the prefilter's one-sided guarantee and exercise its blind spots."""

import random
from dataclasses import replace

import numpy as np
import pytest

from voltroll.lvs import parse_spice, screen, signature

NAND = """* Connectivity only
.subckt nand A B Y VDD VSS
Mp1 Y A VDD VDD p w=2u l=150n
Mp2 Y B VDD VDD p w=2u l=150n
Mn1 Y A mid VSS n w=1u l=150n
Mn2 mid B VSS VSS n w=1u l=150n
.ends nand
"""


@pytest.mark.parametrize(
    "old,new",
    [
        ("mid B VSS", "mid A VSS"),  # wrong gate
        ("VDD VDD p", "VDD VSS p"),  # wrong well
        ("mid B VSS", "other B VSS"),  # open circuit
        ("Y A mid", "Y A Y"),  # shorted channel
        ("mid VSS n", "mid VSS p"),  # wrong device class
        ("Y A VDD", "Y VDD A"),  # distinct terminal types
        ("Mn2 mid B VSS VSS n w=1u l=150n", ""),  # missing device
        ("B Y VDD", "B X VDD"),  # missing output pin
        ("Y VDD VSS", "Y VDD VSS Test"),  # unused extra port
        ("mid B VSS VSS n", "mid B VSS 0 n"),  # explicit ground
    ],
)
def test_detects_nonisomorphic_connectivity(old, new):
    assert old in NAND
    assert (
        screen(parse_spice(NAND), parse_spice(NAND.replace(old, new, 1))) == "different"
    )


def test_pin_identity_and_model_class_policy():
    a = "m1 out gate vss vss nmos"
    b = "x9 Vss GATE OUT VSS my_tech__nfet w=3u"
    pins = ("out", "gate", "vss")
    with pytest.raises(ValueError, match="wrapper"):
        parse_spice(b, pins=pins)
    ref = parse_spice(a, pins=pins)
    equivalent = parse_spice(b, pins=pins[::-1], classes={"my_tech__nfet": "NMOS"})
    assert screen(ref, equivalent) == "unresolved"
    assert (
        screen(ref, parse_spice(b, pins=pins, classes={"my_tech__nfet": "pmos"}))
        == "different"
    )
    rewired = a.replace("out gate", "gate out")
    assert screen(ref, parse_spice(rewired, pins=pins)) == "different"
    assert screen(parse_spice(a), parse_spice(rewired)) == "unresolved"
    assert (
        screen(parse_spice("ma 0 g s b n"), parse_spice("mb d g s 0 n")) == "different"
    )


def test_properties_outside_scope():
    assert (
        screen(parse_spice(NAND), parse_spice(NAND.replace("w=1u", "w=2u")))
        == "unresolved"
    )


def ring(cards):
    return parse_spice(
        "\n".join(f"M{i} t{i} gate t{j} well n" for i, j in enumerate(cards)),
        pins=["gate", "well"],
    )


def test_two_nonisomorphic_regular_graphs_are_unresolved():
    # One six-cycle and two triangles have equal local colours forever.
    a = ring([1, 2, 3, 4, 5, 0])
    b = ring([1, 2, 0, 4, 5, 3])
    for rounds in (1, 6, 32):
        assert screen(a, b, rounds=rounds) == "unresolved"


def permuted(seed):
    rng = random.Random(seed)
    pins = ["vdd", "vss", "a", "b", "y"]
    hidden = [f"x{i}" for i in range(31)]
    nets = pins + hidden
    rename = {s: f"z{i}" for i, s in enumerate(rng.sample(hidden, len(hidden)))}
    ref, alt = [], []
    for i in range(113):
        d, g, s, b = rng.choices(nets, k=4)
        model = rng.choice(["p", "n", "n_lv"])
        ref.append(f"M{i} {d} {g} {s} {b} {model}")
        if rng.random() < 0.5:
            d, s = s, d
        labels = " ".join(rename.get(t, t) for t in [d, g, s, b])
        alt.append(f"Mrenamed{i} {labels} {model}")
    rng.shuffle(alt)
    return parse_spice("\n".join(ref), pins=pins), parse_spice(
        "\n".join(alt), pins=pins
    )


@pytest.mark.parametrize("seed", range(32))
def test_colour_invariance_under_random_permutations(seed):
    a, b = permuted(seed)
    assert screen(a, b, rounds=1 + seed % 8) == "unresolved"


@pytest.mark.parametrize(
    "card",
    [
        "",
        ".model n nmos",
        "* blank\n",
        "R1 a b 1k",
        "M1 d g s n",
        ".include external",
        ".subckt top a a\nm1 a b c d p\n.ends",
        "M1 a b c d m\nm1 d b c d m",
        "M1 a b c d m\n+ w=2u",
        ".subckt a\nm1 a b c d m\n.ends b",
        "M1 a b c d m badparam",
        "M1 a b c d m\n.end\nM2 a b c d m",
        ".subckt x a b\nm1 a b c d m",
    ],
)
def test_unsupported_syntax_fails_closed(card):
    with pytest.raises(ValueError):
        parse_spice(card)


def test_invalid_cuda_indices_rejected_before_dispatch():
    graph = parse_spice(NAND)
    for value in (-1, graph.nets.size):
        bad = graph.nodes.copy()
        bad[0, 0] = value
        with pytest.raises(ValueError, match="terminal"):
            signature(replace(graph, nodes=bad), backend="cuda")
    for kwargs in ({"rounds": 0}, {"rounds": True}, {"backend": "unknown"}):
        with pytest.raises(ValueError):
            signature(graph, **kwargs)


def test_cuda_bit_exact_against_cpu():
    cp = pytest.importorskip("cupy")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable")
    if count == 0:
        pytest.skip("CUDA device unavailable")
    for seed in range(8):
        a, b = permuted(seed)
        for graph in [a, b]:
            cpu = signature(graph, rounds=seed + 1)
            gpu = signature(graph, rounds=seed + 1, backend="cuda")
            for x, y in zip(cpu, gpu, strict=True):
                np.testing.assert_array_equal(x, y)
        assert screen(a, b, backend="cuda") == "unresolved"
    assert (
        screen(
            parse_spice(NAND),
            parse_spice(NAND.replace("mid B VSS", "mid A VSS")),
            backend="cuda",
        )
        == "different"
    )
