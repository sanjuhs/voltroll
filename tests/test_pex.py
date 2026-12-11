"""Independent RC matrix checks and OpenCL differential tests."""

import itertools
import os

import numpy as np
import pytest

from voltroll.pex import main, parse, reduce_pex

DECK = """* representative Magic flatten output, no private payload
.option scale=1u
.subckt block A B
+ GND Spare
R1 A a_1_0# 1k
R2 a_1_0# a_1_1# 500
R3 a_1_1# net2 500
R4 net2 A 2k
R5 net2 mid 10
R6 mid B 20
C1 net2 GND 2f
C2 GND net2 .25f
X0 mid B GND GND sky130_fd_pr__nfet_01v8
+ w=0.65 l=0.15 ad=0.05
.ends block
"""


def _admittance(circuit, s):
    size = len(circuit.names)
    y = np.zeros((size, size), complex)
    for parts, weights in (
        (circuit.resistors, 1 / circuit.resistors.value),
        (circuit.capacitors, s * circuit.capacitors.value),
    ):
        for (a, b), w in zip(parts.ends, weights):
            y[a, a] += w
            y[b, b] += w
            y[a, b] -= w
            y[b, a] -= w
    return y


def _check_schur(original, reduced):
    old, new = parse(original), parse(reduced)
    keep = [old.names.index(name) for name in new.names]
    remove = list(set(range(len(old.names))) - set(keep))
    assert not set(remove) & old.boundary
    for s in (0, 1e12, 2j * np.pi * 1e10):
        y = _admittance(old, s)
        schur = y[np.ix_(keep, keep)]
        if remove:
            schur -= y[np.ix_(keep, remove)] @ np.linalg.solve(
                y[np.ix_(remove, remove)], y[np.ix_(remove, keep)]
            )
        np.testing.assert_allclose(_admittance(new, s), schur, rtol=1e-10, atol=1e-13)


def test_series_and_parallel():
    reduced, report = reduce_pex(DECK, show_nets=True)
    assert report["diagnostic_only"]
    assert report["series_nodes_eliminated"] == 2
    assert report["resistors_out"] == 3
    assert report["capacitors_out"] == 1
    assert report["unused_ports"] == ["spare"]
    assert report["resistor_connected_ports"] == [["a", "b"]]
    assert "X0 mid B GND GND sky130_fd_pr__nfet_01v8\n+ w=0.65" in reduced
    assert "spare" not in str(reduce_pex(DECK)[1])
    np.testing.assert_allclose(
        sorted(parse(reduced).resistors.value), [10.0, 20.0, 1000.0]
    )
    np.testing.assert_allclose(parse(reduced).capacitors.value, [2.25e-15], atol=0)
    _check_schur(DECK, reduced)


def test_topology_and_boundaries():
    deck = """.subckt X A B
R1 A x 1
R2 x y 2
R3 y A 3
R4 j k 1
R5 k l 2
R6 l j 3
R7 C 0 4
R8 0 D 5
R9 A g 1
R10 g B 1
Vtv3mis_0 g g_mc DC -0.01
X2 C D sky130_fd_pr__cap_mim_m3_1 w=2 l=2
.ends
"""
    reduced, report = reduce_pex(deck)
    assert report["series_nodes_eliminated"] == 0
    assert "g_mc" in reduced
    _check_schur(deck, reduced)


def test_ground_and_caps_only():
    deck = ".subckt test A B\nC1 A 0 1p\nC2 0 A 0.2p\n.ends\n"
    reduced, report = reduce_pex(deck)
    assert report["resistors_out"] == 0
    _check_schur(deck, reduced)


def _random_deck(seed):
    rng = np.random.default_rng(seed)
    rows = [".subckt ladder node0 node1 node2 node3"]
    for i in range(8):
        a, b = rng.choice(8, 2, replace=False)
        path = (
            [f"node{a}"]
            + [f"n{i}_{j}" for j in range(rng.integers(0, 10))]
            + [f"node{b}"]
        )
        for left, right in itertools.pairwise(path):
            if rng.random() < 0.5:
                left, right = right, left
            rows.append(f"R{len(rows)} {left} {right} {rng.uniform(10.0, 2000.0)}")
            if rng.random() < 0.1:
                rows.append(f"C{len(rows)} {left} 0 {rng.uniform(1.0, 200.0)}f")
    return "\n".join([*rows, ".ends"])


@pytest.mark.parametrize("seed", range(8))
def test_random_graphs(seed):
    deck = _random_deck(seed)
    reduced, _ = reduce_pex(deck)
    _check_schur(deck, reduced)


@pytest.mark.parametrize(
    "line",
    [
        "Rextra A A 1",
        "Rextra A B 0",
        "Rextra A B -1",
        "Rextra A B inf",
        "Rextra A B 1e309",
        "Rextra A B {r}",
        "Cextra A B 1f ic=0",
        "R1 A B 1",
        ".include secret",
        "B1 A B V=V(x)",
        "X1 A B custom_device",
        "V1 A B 1",
        ".ends wrong",
        ".global X",
        "X1 A B GND GND sky130_fd_pr__nfet_01v8 w={x}",
    ],
)
def test_rejects_unsupported_decks(line):
    with pytest.raises(ValueError):
        reduce_pex(DECK.replace(".ends block", line + "\n.ends block"))


def _opencl_backend():
    if os.getenv("VOLTROLL_TEST_OPENCL"):
        return os.environ["VOLTROLL_TEST_OPENCL"]
    cl = pytest.importorskip("pyopencl")
    try:
        available = any(
            "cl_khr_fp64" in d.extensions.split()
            for p in cl.get_platforms()
            for d in p.get_devices()
        )
    except cl.LogicError:
        available = False
    if not available:
        pytest.skip("FP64 OpenCL device required")
    return "opencl"


def test_opencl_differential():
    backend = _opencl_backend()
    chain = [f"R{i} n{i} n{i + 1} {i + 1}m" for i in range(4097)]
    long_deck = "\n".join([".subckt test n0 n4097", *chain, ".ends"])
    for deck in (DECK, _random_deck(10), long_deck):
        gpu, _ = reduce_pex(deck, backend=backend, verify=True)
        assert gpu == reduce_pex(deck)[0]
    np.testing.assert_allclose(parse(gpu).resistors.value, [4097 * 4098 * 0.0005])


def test_no_clobber(tmp_path, capsys):
    original, out = tmp_path / "raw.sp", tmp_path / "diagnostic.sp"
    original.write_text(DECK)
    main([str(original), "--write-reduced", str(out)])
    assert "spare" not in capsys.readouterr().out.lower()
    assert out.stat().st_mode & 0o077 == 0
    with pytest.raises(SystemExit):
        main([str(original), "--write-reduced", str(original)])
    assert original.read_text() == DECK


def test_signed_magic_capacitance():
    original = DECK.replace("2f", "-2f")
    reduced, report = reduce_pex(original)
    assert report["nonpositive_capacitors"] == 1
    assert report["capacitors_out"] == 2
    _check_schur(original, reduced)


@pytest.mark.parametrize("seed", range(8))
def test_combined_star_and_chain_elimination(seed):
    deck = _random_deck(seed)
    reduced, _ = reduce_pex(deck, max_degree=8, verify=True)
    _check_schur(deck, reduced)


def test_adjacent_stars():
    deck = """.subckt block A B C D E F
R1 A J 1
R2 B J 2
R3 C J 3
R4 H J 4
R5 D H 5
R6 E H 6
R7 F H 7
R8 A B 8
.ends
"""
    reduced, report = reduce_pex(deck, max_degree=4)
    assert report["star_nodes_eliminated"] == 1
    _check_schur(deck, reduced)
    assert report["resistors_out"] == 9  # 6 mesh edges + 3 star edges


def test_opencl_stars():
    backend = _opencl_backend()
    rows = [".subckt block " + " ".join(f"p{i}" for i in range(10))]
    for d in range(3, 11):
        for i in range(d):
            rows.append(f"R{d}_{i} p{i} n{d} {d * 10 + i}.7k")
    deck = "\n".join([*rows, ".ends"])
    reduced, report = reduce_pex(deck, backend, verify=True, max_degree=10)
    assert report["star_nodes_eliminated"] == 8
    _check_schur(deck, reduced)


def test_cuda_differential():
    """Require a CUDA device on request. Never silently switch OpenCL drivers."""
    if os.getenv("VOLTROLL_TEST_CUDA") != "1":
        cp = pytest.importorskip("cupy")
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                pytest.skip("No CUDA device")
        except cp.cuda.runtime.CUDARuntimeError as exc:
            pytest.skip(str(exc))
    from scripts.bench_pex import synthetic, validate

    for seed, count in enumerate((8, 13, 32, 257)):
        deck = synthetic(seed, count)
        ref, _ = reduce_pex(deck, "numpy", max_degree=10)
        candidate, result = reduce_pex(deck, "cuda", verify=True, max_degree=10)
        assert result["star_nodes_eliminated"] == count
        assert result["series_nodes_eliminated"] > 0
        assert validate(ref, candidate) <= 1e-13


def test_benchmark_detects_changes():
    from scripts.bench_pex import validate

    assert validate(DECK, DECK) == 0
    with pytest.raises(AssertionError):
        validate(DECK, DECK.replace("1k", "1.001k"))
    with pytest.raises(AssertionError):
        validate(DECK, DECK.replace("net2 GND 2f", "A GND 2f"))


@pytest.mark.parametrize("seed", range(4))
def test_benchmark_schur(seed):
    from scripts.bench_pex import synthetic, validate

    deck = synthetic(seed, 8)
    reduced, counts = reduce_pex(deck, verify=True, max_degree=10)
    assert counts["star_nodes_eliminated"] == 8
    assert counts["series_nodes_eliminated"] > 0
    _check_schur(deck, reduced)
    assert validate(reduced, reduced) == 0
