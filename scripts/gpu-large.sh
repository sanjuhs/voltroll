#!/usr/bin/env bash
# Disposable CUDA 12 developer image with Linux build tools. See docs/gpu-scale.md.
# Public synthetic fixtures only. This script does not provision hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PYTHONPATH="$PWD" PDK_ROOT="$PWD/build/pdks"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p build
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -m pip install -q 'numpy>=1.24,<2.4' 'cupy-cuda12x==13.6.0' scipy 'klayout>=0.29' pytest pyopencl 'pocl-binary-distribution>=6'
python3 -m pip install --no-deps --target "$PWD/native/build/sdk" -q nvidia-cudss-cu12==0.7.1.6
scripts/fetch-sky130.sh "$PDK_ROOT" >build/pdk.log 2>&1 &
pdkpid=$!
echo "Building ngspice KLU with row scan and solver hook"
JOBS="${JOBS:-10}" scripts/build-ngspice.sh hook-rows >build/hook.log 2>&1 || { tail -40 build/hook.log; exit 1; }
wait "$pdkpid" || { tail -30 build/pdk.log; exit 1; }
trees=("$PWD"/build/src-ngspice-hook-rows.*)
export NGSRC="${trees[0]}" HOOK="$PWD/build/ngspice-hook-rows/bin/ngspice"
export PATH="$PWD/build/ngspice-hook-rows/bin:$PATH"
failed=0
collect() {
    echo "BEGIN $1"
    local label="$1"
    shift
    if "$@"; then echo "PASS $label"; else echo "FAIL $label"; failed=1; fi
    echo "END $label"
}
if [[ "${BATCH_ONLY:-0}" != 1 ]]; then
    collect scale timeout -k 10s 360s python3 scripts/gpu-scale.py
fi
export BATCH_WORKERS="${BATCH_WORKERS:-8}" BATCH_FAST=1
for side in ${BATCH_SIDES:-8 16 32 64}; do
    [[ "$side" =~ ^[1-9][0-9]*$ ]] || exit 2
    export BATCH_ROWS="$side" BATCH_COLS="$side"
    collect "batch$side" timeout -k 10s 420s bash native/batch/bench.sh
done
echo "SUITE_EXIT $failed"
exit "$failed"
