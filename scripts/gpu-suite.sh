#!/usr/bin/env bash
# All cases are public and generated locally on a fresh, disposable GPU worker.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" POCL_MAX_PTHREAD_COUNT=4 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 VOLTROLL_TEST_SRAM=cuda VOLTROLL_TEST_CUDA=1
export PDK_ROOT="$PWD/build/pdks"
export TEST_REUSE=1
mkdir -p build/reports
python3 -m pip install -q 'numpy>=1.24,<2.4' 'cupy-cuda12x==13.6.0' scipy 'klayout>=0.29' pytest pyopencl 'pocl-binary-distribution>=6'
failed=0
collect() {
    local label="$1"
    shift
    local path="build/reports/$label.log"
    echo "BEGIN $label"
    if "$@" >"$path" 2>&1; then
        echo "PASS $label"
    else
        echo "FAIL $label"
        failed=1
    fi
    tail -c 11000 "$path"
    echo
    echo "END $label"
}
# Keep CPU and GPU benchmarks sequential to avoid sharing either device.
collect ngspice bash scripts/gpu-smoke.sh
export PATH="$PWD/build/ngspice-hook/bin:$PATH"
for name in sram geometry pex constraints antenna lvs hpwl; do
    collect "$name" python3 "scripts/bench_$name.py"
done
collect pytest python3 -m pytest -q -rs
echo "SUITE_EXIT $failed"
exit "$failed"
