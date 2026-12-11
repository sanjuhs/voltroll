"""Probe the actual ngspice 47 bin selector before a trusted, flattened transient."""

import math
import os
import re
import subprocess
from pathlib import Path

from .bins import _INIT, _LIB, _bins, _stage

_GEOMETRY = re.compile(r"(w|l|ad|as|pd|ps|nrd|nrs|sa|sb|sd)=([0-9.]+(?:e[+-]?[0-9]+)?)")
_INCLUDE = re.compile(r'(?im)^\.include[ \t]+"([^"\n]+)"[ \t]*$')


def dimensions(pex):
    """Only literal single-finger n/p devices. Retain original W/L spellings."""
    sizes = set()
    groups = []
    for raw in re.sub(r"\n\s*\+", " ", pex.lower()).splitlines():
        words = raw.split()
        if not words or words[0].startswith("*"):
            continue
        key = words[0]
        if key in (".subckt", ".ends"):
            groups.append(key)
            continue
        if key.startswith(("r", "c", "v")):
            continue
        if not (
            key.startswith("x")
            and len(words) >= 8
            and re.fullmatch(r"sky130_fd_pr__[np]fet_01v8", words[5])
        ):
            raise ValueError("unsupported device or directive in PEX")
        attrs = {}
        for word in words[6:]:
            m = _GEOMETRY.fullmatch(word)
            if not m or m[1] in attrs or not math.isfinite(float(m[2])):
                raise ValueError("unexpected parameter")
            attrs[m[1]] = m[2]
        if any(float(attrs.get(k, "0")) <= 0 for k in ("w", "l")):
            raise ValueError("missing literal W or L")
        sizes.add((words[5], attrs["w"], attrs["l"]))
    if groups != [".subckt", ".ends"] or not 1 <= len(sizes) <= 256:
        raise ValueError("expected one small set of distinct transistor geometries")
    return sorted(sizes)


def specialize(text, folder):
    """Return a new deck that keeps the union of all selected bins for this PEX."""
    matches = _LIB.findall(text)
    inc = _INCLUDE.findall(text)
    if len(matches) != 1 or len(inc) != 1 or not Path(inc[0]).is_absolute():
        raise ValueError("expected one corner and one absolute PEX file")
    path, corner = matches[0]
    corner = corner.lower()
    lib = Path(path)
    if not lib.is_absolute() or not re.fullmatch(r"[\w./+-]+", str(folder.resolve())):
        raise ValueError("requires simple absolute paths")
    directives = []
    calls = 0
    for raw in text.lower().splitlines()[1:]:
        words = raw.split()
        if not words or words[0].startswith("*"):
            continue
        first = words[0]
        if first.startswith("."):
            if first not in (
                ".lib",
                ".temp",
                ".option",
                ".include",
                ".meas",
                ".tran",
                ".end",
                ".ic",
            ):
                raise ValueError("unexpected testbench directive")
            directives.append(words)
        elif first == "xdut" and "=" not in raw:
            calls += 1
        elif first[0] not in "rvc":
            raise ValueError("unexpected testbench element")
    tags = [words[0] for words in directives]
    if (
        calls != 1
        or ".meas" not in tags
        or any(
            tags.count(tag) != 1
            for tag in (".lib", ".temp", ".include", ".tran", ".end")
        )
    ):
        raise ValueError("expected one measured PEX transient")
    if [words for words in directives if words[0] == ".option"] != [
        [".option", "klu", "method=gear", "reltol=2e-3", "abstol=1e-12", "vntol=1e-6"]
    ]:
        raise ValueError("expected unmodified ngspice settings")
    # The wrapper uses its default finger count and receives geometry in um.
    # Do not reuse this for an arbitrary SPICE deck or parameterized hierarchy.
    sizes = dimensions(Path(inc[0]).read_text())
    probe_dir = folder / "probe"
    probe_dir.mkdir(mode=0o700, parents=True)
    kinds = {
        f"x{i}": device.split("__")[1][0] for i, (device, _, _) in enumerate(sizes)
    }
    universe = {
        f"{k}short_model.{i}" for k in set(kinds.values()) for i in range(1, 49)
    }
    _stage(lib, corner, universe, probe_dir)
    lines = [
        "* geometry selector",
        f'.lib "{probe_dir.resolve()}/slim.lib" {corner}',
        ".option klu",
        "V1 v 0 1",
        "R1 v 0 1k",
    ]
    lines += [f"x{i} 0 0 0 0 {dev} w={w} l={l}" for i, (dev, w, l) in enumerate(sizes)]
    lines += [".control", "op", "show all : model", "quit", ".endc", ".end"]
    (probe_dir / "probe.cir").write_text("\n".join(lines) + "\n")
    (probe_dir / ".spiceinit").write_text(_INIT)
    env = dict(
        os.environ,
        HOME=str(probe_dir.resolve()),
        OMP_THREAD_LIMIT="1",
        VOLTROLL_LINEAR="",
    )
    proc = subprocess.run(
        ["ngspice", "-b", "probe.cir"],
        cwd=probe_dir,
        env=env,
        timeout=60,
        text=True,
        capture_output=True,
        check=True,
    )
    log = proc.stdout + "\n" + proc.stderr
    if "ngspice-47 done" not in log or re.search(
        r"(?i)error:|aborted|failed to converge", log
    ):
        raise ValueError("unexpected probe result")
    selected = set(_bins(log, kinds).values())
    _stage(lib, corner, selected, folder)
    return _LIB.sub(lambda m: f'.lib "{folder.resolve()}/slim.lib" {corner}', text)
