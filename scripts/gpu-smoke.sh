#!/usr/bin/env bash
# Disposable Linux CUDA worker only. Public examples. Does not provision anything.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -m pip install -q "numpy>=1.24,<2.4" "cupy-cuda12x==13.6.0"
# CUDA 12.9 devel images already contain runtime, nvcc, NVRTC and cuBLAS.
python3 -m pip install --no-deps --target "$PWD/native/build/sdk" -q nvidia-cudss-cu12==0.7.1.6
sdk="$PWD/native/build/sdk/nvidia/cu12"
export LD_LIBRARY_PATH="$sdk/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-/usr/lib}"
export CUDA=/usr/local/cuda NVCC=/usr/local/cuda CUDSS="$sdk" CUBLAS=/usr/local/cuda
# Makefile expects a pip-style lib/ layout for CUDA. Use a local, read-only link.
mkdir -p native/build/sys
ln -s /usr/local/cuda/include native/build/sys/include
ln -s /usr/local/cuda/lib64 native/build/sys/lib
export CUDA="$PWD/native/build/sys"
export CUBLAS="$CUDA"
hook="$PWD/build/ngspice-hook/bin/ngspice"
jobs=${JOBS:-10}
mkdir -p build
JOBS="$jobs" scripts/build-ngspice.sh hook >build/hook.log 2>&1 &
buildpid=$!
scripts/fetch-sky130.sh "$PWD/build/pdks" >build/pdk.log 2>&1 &
pdkpid=$!
fail=0
check() {
    echo "RUN $*"
    if ! "$@"; then fail=1; echo "FAILED $*"; fi
}
check python3 -m voltroll.sram --backend cuda --batch 2048 --repeat 5
check python3 -m voltroll.sram --backend cuda --batch 32768 --repeat 5
check make -C native test-cuda
if ! wait "$buildpid"; then tail -40 build/hook.log; exit 1; fi
export PATH="$(dirname "$hook"):$PATH"
check python3 -m voltroll.sram --backend cuda --batch 2048 --repeat 5 --check 32
check make -C native test-cuda-ngspice NGSPICE="$hook"
lib="$PWD/native/build/libvoltroll_cudss.so"
check python3 scripts/mismatch_example.py build/basic.sp
check python3 scripts/check_constraints.py "$hook" "$lib" build/basic.sp --pairs 1
if wait "$pdkpid"; then
    export PDK_ROOT="$PWD/build/pdks"
    sky="$PDK_ROOT/sky130A/libs.tech/combined/sky130.lib.spice"
    check python3 native/tests/check_ngspice.py "$hook" "$lib" --gpu --sky130-lib "$sky"
    check python3 scripts/mismatch_example.py build/sky.sp --sky130 "$sky"
    check python3 scripts/check_constraints.py "$hook" "$lib" build/sky.sp --pairs 1
    if [[ "${TEST_REUSE:-0}" == "1" ]]; then
        check make -C native cuda-reuse
        reuse="$PWD/native/build/libvoltroll_cudss_reuse.so"
        check python3 native/tests/check_ngspice.py "$hook" "$reuse" --gpu --sky130-lib "$sky"
        check python3 scripts/check_constraints.py "$hook" "$reuse" build/sky.sp --pairs 1
    fi
    check c++ -std=c++17 -O3 -fPIC -shared native/constraint_fold.cpp -ldl -o build/fold.so
    export VOLTROLL_FOLDED_SOLVER="$lib"
    check python3 scripts/check_constraints.py "$hook" "$PWD/build/fold.so" build/sky.sp --pairs 1
else
    tail -10 build/pdk.log
    fail=1
fi
echo "GPU smoke test status $fail"
exit "$fail"
