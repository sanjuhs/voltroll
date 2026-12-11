#!/usr/bin/env bash
# Linux x86-64. Needs Git, GCC/G++, make, m4, autoconf, automake,
# libtool, bison, flex, and Python 3 (for the optional hook).
# Example: JOBS=4 scripts/build-ngspice.sh hook "$PWD/build/ngspice-hook"
set -euo pipefail
usage() { echo "usage: $0 [stock|hook|rows|hook-rows|indexed] [PREFIX]" >&2; exit 2; }
(( $# <= 2 )) || usage
mode=${1:-stock}
case "$mode" in stock|hook|rows|hook-rows|indexed) ;; *) usage ;; esac
jobs=${JOBS:-4}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || usage
project=$(cd -- "$(dirname -- "$0")/.." && pwd)
dest=${2:-"$PWD/build/ngspice-$mode"}
mkdir -p -- "$dest"
prefix=$(cd -- "$dest" && pwd)
if [[ -n "$(ls -A -- "$prefix")" ]]; then
    echo "Use an empty install prefix to keep builds separate: $prefix" >&2
    exit 1
fi
src=$(mktemp -d "$(dirname -- "$prefix")/src-ngspice-$mode.XXXXXXXX")
echo "ngspice source will be retained in $src"
git clone --depth 1 --branch ngspice-47 https://github.com/ngspice/ngspice.git "$src"
cd -- "$src"
test "$(git rev-parse HEAD)" = a80f6e3e95d51534905b1f23410a951802666656
if [[ "$mode" == indexed ]]; then
    python3 "$project/native/patch_lookup.py" "$src"
fi
if [[ "$mode" == rows || "$mode" == hook-rows || "$mode" == indexed ]]; then
    python3 "$project/native/patch_rows.py" "$src"
fi
if [[ "$mode" == hook || "$mode" == hook-rows ]]; then
    python3 "$project/native/patch_ngspice.py" "$src"
    export LIBS="-ldl ${LIBS:-}"
fi
./autogen.sh
CFLAGS="${CFLAGS:--O2 -g0}" ./configure --prefix="$prefix" --without-x --without-readline --enable-klu --enable-openmp
make -j"$jobs"
make install
banner=$("$prefix/bin/ngspice" --version 2>&1)
printf '%s\n' "$banner"
grep -q 'ngspice-47' <<<"$banner"
grep -q 'KLU' <<<"$banner"
echo "Use $prefix/bin/ngspice for the $mode build."
