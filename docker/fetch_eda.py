"""Stage digest-checked public Linux/amd64 EDA tools and SKY130A under DEST/foss.

Use Python 3.12+, ca-certificates and the zstd CLI. Optional --cache stores
the original compressed blobs, which are rechecked on every invocation.
No Docker socket, registry login or private benchmark checkout is needed.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

# Individual COPY layers of hpretl/iic-osic-tools:2026.11 linux/amd64.
# Index sha256:bc8a36ad88a3c9a8edf24cb4fa97141aaa570e1243be50b28eb90f980498e380
REPOSITORY = "hpretl/iic-osic-tools"
LAYERS = {
    "klayout": "0d9b89eea5715c99313ed4920d7e0fce97013b426a3b628237dea76c2a550ca2",
    "magic": "571b3a209d73fc1c20ba9adda06a9464668e73061eb6ac83b9fd0b0c96893403",
    "netgen": "4eae0698f92cb7606f65bcbd57faee448bec7e525f49a2015595044c346869d7",
    "ngspice": "d29758498a2aa979bd4c7a7870fac705a0fea960c298598a9c271c0773e07fa7",
    "openroad": "ff5f6b27ee6dd8e7654cbf441056c216f3632be26cd07cb000b8250d7e7c8126",
    "xyce": "471bd640c1026345c125516da20c241e1e7afeab89bdd4e3905a833d55d526fc",
    "yosys": "e5531d7295920e37a07225676a0e76ee56e9f7d9535f8cc40303630668ccb0f0",
}
CIEL = (
    "https://github.com/fossi-foundation/ciel-releases/releases/download/"
    "sky130-1689ac3f2dc763876eaf967227c7dfe831b031ae"
)
PDK = {
    "common": "92e3deed352b9a1aa53d47bc8f3de75e40dec013809c109d36ed4e8d13f74036",
    "sky130_fd_pr": "79ac105aa2710acf358572aa3762b065bcdd9ed408dc64f3c32d9fb71cdd287e",
    "sky130_fd_sc_hd": "388d5aacc5dd70b2b79fd12507209cda9eea02edac65321841f0c161b34620ee",
}
HD_ROOT = "sky130A/libs.ref/sky130_fd_sc_hd/"
HD_FILES = {
    HD_ROOT + "lef/sky130_fd_sc_hd.lef",
    HD_ROOT + "techlef/sky130_fd_sc_hd__nom.tlef",
    HD_ROOT + "lib/sky130_fd_sc_hd__tt_025C_1v80.lib",
}


def layer_request(digest):
    token_url = (
        "https://auth.docker.io/token?service=registry.docker.io"
        f"&scope=repository:{REPOSITORY}:pull"
    )
    with urlopen(token_url, timeout=60) as response:
        token = json.load(response)["token"]
    request = Request(
        f"https://registry-1.docker.io/v2/{REPOSITORY}/blobs/sha256:{digest}"
    )
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


def verify(path, digest):
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {path.name}")


def fetch(cache, name, digest, pdk=False):
    path = cache / (name + (".tar.zst" if pdk else ".tar.gz"))
    if path.exists():
        verify(path, digest)
    else:
        url = f"{CIEL}/{path.name}" if pdk else layer_request(digest)
        with TemporaryDirectory(dir=cache) as temp:
            tmp = Path(temp) / path.name
            with urlopen(url, timeout=180) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            verify(tmp, digest)
            tmp.replace(path)
    print(f"Verified {path.name}", flush=True)
    return path


def install(dest, cache):
    if (dest / "foss").exists() or (dest / "foss").is_symlink():
        raise FileExistsError("Choose a fresh staging directory without a foss tree")
    cache.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as staging:
        root = Path(staging)
        for name, digest in LAYERS.items():
            path = fetch(cache, name, digest)
            with tarfile.open(path, "r:gz") as files:
                files.extractall(root, filter="data")
        pdks = root / "foss/pdks"
        for name, digest in PDK.items():
            path = fetch(cache, name, digest, pdk=True)
            with subprocess.Popen(
                ["zstd", "-dc", "--", path], stdout=subprocess.PIPE
            ) as proc:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as files:
                    for member in files:
                        if not member.name.startswith("sky130A/"):
                            continue
                        if name == "sky130_fd_sc_hd" and member.name not in HD_FILES:
                            continue
                        files.extract(member, pdks, filter="data")
                # Consume trailing archive padding so zstd can verify its checksum.
                while proc.stdout.read(1 << 20):
                    pass
                if proc.wait():
                    raise RuntimeError(f"Cannot decompress {path.name}")
        for name in HD_FILES:
            if not (pdks / name).is_file():
                raise RuntimeError(f"Missing file {name}")
        (root / "foss").rename(dest / "foss")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    # Keep tools readable by the non-root runtime user even with a private umask.
    os.umask(0o022)
    with TemporaryDirectory() as transient:
        install(args.dest, args.cache or Path(transient))
