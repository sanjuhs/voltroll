#!/bin/bash
# Called from the Docker build. Keep the CUDA and CPU stacks in one environment.
set -euo pipefail
bash /src/docker/build-native.sh >/tmp/build.log 2>&1 || { tail -60 /tmp/build.log; exit 1; }
python3 -m venv /opt/env
. /opt/env/bin/activate
if [ -d /input/wheels ]; then export PIP_NO_INDEX=1 PIP_FIND_LINKS=/input/wheels; fi
pip install --no-cache-dir setuptools==80.9.0 wheel==0.45.1 numpy==2.2.6
pip install --no-cache-dir --no-build-isolation -r /src/docker/requirements.txt
pip check
make -C /src/native cuda BUILD=/opt/voltroll NVIDIA=/opt/env/lib/python3.12/site-packages/nvidia
python3 /src/docker/fetch_eda.py /stage --cache /input/eda
