#!/bin/bash
# Keep both solvers on the same ngspice commit, compiler and runtime files.
set -euo pipefail
src=/tmp/ng
mkdir "$src" /opt/stock /opt/voltroll
if test -f /input/source.tar.gz; then
    cp /input/source.tar.gz /tmp/ng.tar.gz
else
    python3 -c 'from urllib.request import urlretrieve
urlretrieve("https://codeload.github.com/ngspice/ngspice/tar.gz/a80f6e3e95d51534905b1f23410a951802666656", "/tmp/ng.tar.gz")'
fi
echo 'c6b166d99fef4902135a3d1cd1aee913837beba101a949b93e030ead7f8e20eb  /tmp/ng.tar.gz' | sha256sum -c -
tar xzf /tmp/ng.tar.gz --strip-components=1 -C "$src"
cd "$src"
./autogen.sh
CFLAGS="-O2 -g0" LIBS=-ldl ./configure --prefix=/opt/ng --without-x --without-readline --enable-klu --enable-openmp
make -j"${JOBS:-4}"
cp src/ngspice /opt/stock/
for patch in lookup rows ngspice; do
    python3 "/src/native/patch_$patch.py" "$src"
done
make -j"${JOBS:-4}"
make install
cp COPYING /opt/ng/
for exe in /opt/stock/ngspice /opt/ng/bin/ngspice; do
    "$exe" --version | grep KLU
done
