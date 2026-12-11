"""Content-addressed replay for private, immutable, deterministic workers only.

There is no final-verdict cache. Each new grade still runs the decision logic.
The operator-supplied digest covers the *whole* environment, including all
transitive PDK dependencies, Grader, Python, tool binaries, flags and startup.
"""

import fcntl
import hashlib
import json
import os
import re
import struct
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def write_json(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(encode(data))
    os.replace(tmp.name, path)


@contextmanager
def slots(path, count):
    """One advisory lock per slot, shared across jobs on a single Linux host."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if count <= 0:
        raise ValueError("slot count must be positive")
    while True:
        for i in range(count):
            with (path / str(i)).open("a+b") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield i
                return
        time.sleep(0.01)


def gds_key(raw):
    """Ignore only GDSII timestamps, validating record boundaries to ENDLIB."""
    data = bytearray(raw)
    i = 0
    if not raw.startswith(b"\x00\x06\x00\x02"):
        return digest(raw)
    while i + 4 <= len(data):
        size, typ = struct.unpack_from(">HH", data, i)
        if size < 4 or size % 2 or i + size > len(data):
            break
        if typ in (0x0102, 0x0502) and size == 28:  # BGNLIB, BGNSTR
            data[i + 4 : i + 28] = bytes(24)
        if typ == 0x0400 and size == 4 and not any(data[i + 4 :]):
            return digest(data)
        i += size
    return digest(raw)


def physical_key(gds, spice, top, ports, timeout):
    # Do not assume a submitted schematic is self-contained if it can read files.
    if not gds.is_file() or not spice.is_file():
        return
    raw = spice.read_bytes()
    if re.search(rb"(?im)^\s*\.(?!subckt\b|ends?\b|param\b)", raw):
        return
    return [
        gds.name,
        gds_key(gds.read_bytes()),
        spice.name,
        digest(raw),
        top,
        list(ports),
        timeout,
    ]


def deck_key(text, timeout):
    """Accept just the known generated, deterministic, one-PEX transient dialect."""
    lines = text.splitlines()
    includes = []
    libs = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("."):
            continue
        kind = stripped.split()[0].lower()
        if kind == ".include":
            match = re.fullmatch(r'\.include\s+"([^"]+)"', stripped, re.IGNORECASE)
            if not match or not Path(match[1]).is_absolute():
                return
            pex = Path(match[1]).read_bytes()
            if re.search(rb"(?im)^\s*\.(?!subckt\b|ends?\b)", pex):
                return
            includes.append(digest(pex))
            lines[i] = ".include PEX"
        elif kind == ".lib":
            match = re.fullmatch(
                r'\.lib\s+"([^"]+)"\s+(?:tt|ss|ff)', stripped, re.IGNORECASE
            )
            if not match or not Path(match[1]).is_absolute():
                return
            libs.append(digest(Path(match[1]).read_bytes()))
        elif kind not in {
            ".meas",
            ".measure",
            ".option",
            ".options",
            ".temp",
            ".tran",
            ".end",
        }:
            return
    if len(includes) == len(libs) == 1 and re.search(r"(?im)^\.tran\s", text):
        return [lines, includes, libs, timeout]


class Cache:
    def __init__(self, root, runtime_id, config):
        if not re.fullmatch(r"[a-f0-9]{64}", runtime_id or ""):
            raise ValueError(
                "cache requires a SHA-256 of the immutable grading environment"
            )
        self.root = Path(root) / digest(encode(["vr-1", runtime_id, config]))
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)

    def run(self, kind, identity, compute, valid):
        if identity is None:
            return compute(), "bypass"
        key = digest(encode([kind, identity]))
        path = self.root / (key + ".json")
        # Identical concurrent jobs coalesce, including across worker processes.
        with (self.root / (key + ".lock")).open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                try:
                    obj = json.loads(path.read_bytes())
                    data = obj["data"]
                    if obj["check"] == digest(encode([key, data])) and valid(data):
                        return data, "hit"
                except (KeyError, TypeError, ValueError, OverflowError):
                    pass
            data = compute()
            if valid(data):
                write_json(path, {"data": data, "check": digest(encode([key, data]))})
                return data, "miss"
            return data, "uncached"
