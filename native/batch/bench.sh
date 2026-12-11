#!/usr/bin/env bash
# Use the local hook source tree, its KLU library, and the pinned PDK.
# The default benchmark requires a CUDA device and a cuDSS 0.7.1 SDK.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --cpu-only ) ]]; then
    echo "usage: bash native/batch/bench.sh [--cpu-only]" >&2
    exit 2
fi
if [[ -z "${NGSRC:-}" ]]; then
    shopt -s nullglob
    trees=("$PWD"/build/src-ngspice-hook.*)
    if [[ ${#trees[@]} != 1 ]]; then
        echo "Set NGSRC to the unique built ngspice-47 source directory." >&2
        exit 2
    fi
    NGSRC=${trees[0]}
fi
hook=${HOOK:-$PWD/build/ngspice-hook/bin/ngspice}
pdk=${PDK_ROOT:-$PWD/build/pdks}
klu="$NGSRC/src/maths/KLU/.libs/libKLU.a"
[[ -f "$klu" && -x "$hook" ]] || { echo "Build the ngspice 47 hook first" >&2; exit 2; }
mkdir -p "${BATCH_ROOT:-$PWD/build}"
run=$(mktemp -d "${BATCH_ROOT:-$PWD/build}/ubatch.XXXXXXXX")
flags=(-std=c++17 -O3 -Wall -Wextra -I"$NGSRC/src/include/ngspice")
libs=("$klu")
if [[ ${1:-} == --cpu-only ]]; then
    flags+=(-DVR_BATCH_CPU_ONLY)
else
    cuda=${CUDA:-/usr/local/cuda}
    cudss=${CUDSS:-$PWD/native/build/sdk/nvidia/cu12}
    nvcc=${NVCC:-$cuda}
    flags+=(-I"$cudss/include" -I"$cuda/include" -I"$nvcc/include")
    libs+=(-L"$cudss/lib" -L"$cuda/lib64" -L"$cuda/lib" -l:libcudss.so.0 -l:libcudart.so.12)
    export LD_LIBRARY_PATH="$cudss/lib:$cuda/lib64:$cuda/lib:${LD_LIBRARY_PATH:-/usr/lib}"
fi
"${CXX:-c++}" "${flags[@]}" native/batch/bench.cpp "${libs[@]}" -o "$run/bench"
capture=scripts/capture-mna.c
if [[ ${BATCH_FAST:-0} == 1 ]]; then capture=native/batch/first.c; fi
"${CC:-cc}" -O2 -fPIC -shared "$capture" -o "$run/capture.so"
python3 native/batch/capture.py "$run" "$hook" "$pdk/sky130A/libs.tech/combined/sky130.lib.spice"
