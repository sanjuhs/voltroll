"""Oracle-checked ngspice library specialization for trusted flat 1.8 V test decks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path

_LIB = re.compile(r'(?im)^\.lib[ \t]+"([^"\n]+)"[ \t]+(tt|ss|ff)[ \t]*$')
_SHA = "48de7c677e2c6e7d09b2559279de9f818be71010a4aa933d728eb4db3b133c84"
_FET_SHA = {
    "n": "e90265f1a1b6057fbb4324a2e5d2b4ff8d6e5028314daec563eda1defb3a91de",
    "p": "8a0d819cb50c660122385f0da623683b855d38906824f2ca7ef7a83d961bda94",
}
_INIT = "set ngbehavior=hsa\nset ng_nomodcheck\nset num_threads=1\n"


def inspect_deck(text):
    devices = {}
    measures = set()
    commands = []
    for line in text.lower().splitlines()[1:]:
        words = line.split()
        if not words or words[0].startswith("*"):
            continue
        tag = words[0]
        if tag.startswith("."):
            if tag not in (".temp", ".option", ".lib", ".ic", ".tran", ".meas", ".end"):
                raise ValueError(f"unsupported directive {tag}")
            commands.append(tag)
            if tag == ".meas":
                if len(words) < 5 or words[1] != "tran" or words[2] in measures:
                    raise ValueError("ambiguous transient measurement")
                measures.add(words[2])
        elif tag.startswith("x"):
            if len(words) < 6 or tag in devices or not re.fullmatch(r"x\w+", tag):
                raise ValueError("expected unique flat instances")
            match = re.fullmatch("sky130_fd_pr__([np])fet_01v8", words[5])
            if not match:
                raise ValueError("only standard nfet/pfet_01v8 wrappers supported")
            devices[tag] = match[1]
        elif tag[0] not in "rcvi":
            raise ValueError(f"unsupported element {tag}")
    if (
        not devices
        or not measures
        or len(_LIB.findall(text)) != 1
        or any(commands.count(x) != 1 for x in (".lib", ".tran", ".end"))
        or not text.rstrip().lower().endswith("\n.end")
    ):
        raise ValueError(
            "need one absolute quoted combined library and one measured transient"
        )
    return devices, measures


def _bins(log, devices):
    selected = {}
    for instance, model in re.findall(
        r"\b(x\w+):([np]short_model\.\d+)\b", log.lower()
    ):
        if instance in selected or devices.get(instance) != model[0]:
            raise ValueError("ambiguous model selection")
        selected[instance] = model
    if selected.keys() != devices.keys():
        raise ValueError("ngspice did not report every selected bin")
    return selected


def _raw(path):
    """Hash header and finite FP64 payload in bounded memory, ignoring volatile metadata."""
    with path.open("rb") as source:
        for line in source:
            if line.startswith(b"Plotname: "):
                break
        else:
            raise ValueError("missing plot name")
        data = hashlib.sha256(line.removeprefix(b"Plotname: "))
        if line != b"Plotname: Transient Analysis\n":
            raise ValueError("expected binary real transient")
        fields = [source.readline() for _ in range(3)]
        counts = re.fullmatch(
            rb"Flags: real\nNo. Variables: (\d+)\nNo. Points: (\d+)\n", b"".join(fields)
        )
        if not counts:
            raise ValueError("expected real count fields")
        n, k = map(int, counts.groups())
        data.update(b"".join(fields))
        for line in source:
            data.update(line)
            if line == b"Binary:\n":
                break
        else:
            raise ValueError("missing binary separator")
        remaining = 8 * n * k
        if min(n, k) < 1 or path.stat().st_size - source.tell() != remaining:
            raise ValueError("invalid waveform size")
        while remaining:
            block = source.read(min(remaining, 1 << 20))
            if (
                not block
                or len(block) % 8
                or not all(math.isfinite(x[0]) for x in struct.iter_unpack("d", block))
            ):
                raise ValueError("invalid or nonfinite waveform")
            data.update(block)
            remaining -= len(block)
    return {"vectors": n, "points": k, "waveform_sha256": data.hexdigest()}


def _run(directory, text, devices, measures):
    directory.mkdir()
    (directory / ".spiceinit").write_text(_INIT)
    probe = (
        text.rstrip()[:-4]
        + ".control\nrun\nwrite all.raw all\nshow all : model\nquit\n.endc\n.end\n"
    )
    (directory / "probe.cir").write_text(probe)
    env = dict(
        os.environ,
        HOME=str(directory),
        OMP_THREAD_LIMIT="1",
        NGSPICE_MEAS_PRECISION="15",
    )
    env.pop("VOLTROLL_LINEAR", None)
    exe = shutil.which("ngspice")
    if not exe:
        raise FileNotFoundError("ngspice")
    start = time.monotonic()
    result = subprocess.run(
        [str(Path(exe).absolute()), "-b", "probe.cir"],
        cwd=directory,
        env=env,
        check=True,
        timeout=900,
        capture_output=True,
        text=True,
    )
    seconds = time.monotonic() - start
    log = result.stdout + "\n" + result.stderr
    (directory / "run.log").write_text(log)
    if (
        "ngspice-47 done" not in log
        or "Using KLU as Direct Linear Solver" not in log
        or re.search(r"(?i)error:|aborted|timestep too small", log)
    ):
        raise RuntimeError("incomplete ngspice 47 KLU run")
    values = {}
    for name in measures:
        matches = re.findall(rf"(?im)^{re.escape(name)}[ \t]*=[ \t]*(\S+)", log)
        if len(matches) != 1 or not math.isfinite(float(matches[0])):
            raise ValueError("bad measure")
        values[name] = matches[0]
    return seconds, _bins(log, devices), values, _raw(directory / "all.raw")


def _stage(lib, corner, chosen, out):
    original = lib.read_bytes()
    if hashlib.sha256(original).hexdigest() != _SHA:
        raise ValueError("wrong combined library revision")
    section = (
        original.decode()
        .split(".lib " + corner + "\n", 1)[1]
        .split(".include continuous/models_fet.spice", 1)[0]
    )
    content = f".lib {corner}\n" + re.sub(
        r"\.include (\S+)", lambda m: f'.include "{lib.parent / m[1]}"', section
    )
    for kind in sorted({x[0] for x in chosen}):
        source = (
            lib.parent / "continuous/models_fet" / f"sky130_fd_pr__{kind}fet_01v8.spice"
        )
        wrapper = source.read_bytes()
        if hashlib.sha256(wrapper).hexdigest() != _FET_SHA[kind]:
            raise ValueError("wrong model wrapper revision")
        pieces = re.split(r"(?m)(?=^\.(?:model|ends)\b)", wrapper.decode())
        kept = [
            s for s in pieces if not s.startswith(".model") or s.split()[1] in chosen
        ]
        if {s.split()[1] for s in kept if s.startswith(".model")} != {
            x for x in chosen if x[0] == kind
        }:
            raise ValueError("model not found")
        (out / f"{kind}.spice").write_text("".join(kept))
        content += f".include {kind}.spice\n"
    (out / "slim.lib").write_text(content + f".endl {corner}\n")


def verify(deck: Path, out: Path):
    text = deck.read_text()
    devices, measures = inspect_deck(text)
    path, corner = _LIB.findall(text)[0]
    lib = Path(path)
    if not lib.is_absolute() or hashlib.sha256(lib.read_bytes()).hexdigest() != _SHA:
        raise ValueError("expected pinned absolute combined library")
    out = out.resolve()
    out.mkdir(parents=True, mode=0o700)
    baseline, selected, values, raw = _run(out / "stock", text, devices, measures)
    chosen = set(selected.values())
    _stage(lib, corner.lower(), chosen, out)
    slim = _LIB.sub(lambda m: f'.lib "{out / "slim.lib"}" {corner}', text)
    trial, *actual = _run(out / "staged", slim, devices, measures)
    if actual != [selected, values, raw]:
        raise RuntimeError("library rejected, bin map, waveform or measurement differs")
    report = dict(
        corner=corner,
        devices=len(devices),
        models=sorted(chosen),
        measures=len(values),
        stock_seconds=baseline,
        staged_seconds=trial,
        deck_sha256=hashlib.sha256(text.encode()).hexdigest(),
        **raw,
    )
    (out / ".spiceinit").write_text(_INIT)
    (out / "verified.cir").write_text(slim)
    (out / "verified.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.deck, args.out)))
