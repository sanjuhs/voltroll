ARG UBUNTU=ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
FROM ${UBUNTU} AS runtime
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3 python3-venv tcl tk libgl1 libglu1-mesa libxaw7 libxft2 libcairo2 \
    libx11-xcb1 libxcb-cursor0 libxkbcommon-x11-0 libqt6core5compat6 libqt6multimedia6 \
    libqt6printsupport6t64 libqt6sql6t64 libqt6svg6 libqt6uitools6 libqt6xml6t64 qt6-qpa-plugins \
    libgit2-1.7 libruby3.2 libpython3.12t64 libfftw3-double3 libgomp1 libblas3 liblapack3 libamd3 \
    libboost-filesystem1.83.0 libtomlplusplus3t64 libreadline8t64 libopenmpi3t64 openmpi-bin \
    libxss1 libxrender1 libxt6t64 libxext6 libxi6 libxrandr2 libxmu6 libxpm4 libgfortran5 \
    && rm -rf /var/lib/apt/lists/*
FROM runtime AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential autoconf automake libtool bison flex python3-dev zstd \
    && rm -rf /var/lib/apt/lists/*

FROM builder AS stack
ARG JOBS=4
RUN --mount=type=bind,source=docker,target=/src/docker \
    --mount=type=bind,source=native,target=/src/native \
    --mount=type=bind,source=docker/cache,target=/input,rw \
    bash /src/docker/build-runtime.sh

FROM runtime AS worker
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PDK_ROOT=/foss/pdks PDK=sky130A OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    OMPI_MCA_mtl=^psm QT_QPA_PLATFORM=offscreen HOME=/tmp KLAYOUT_HOME=/tmp/klayout \
    PYTHONPATH=/opt/voltroll:/opt/grader \
    PATH=/opt/env/bin:/opt/ng/bin:/foss/tools/magic/bin:/foss/tools/netgen/bin:/foss/tools/klayout:/foss/tools/xyce/bin:/foss/tools/yosys/bin:/foss/tools/openroad/bin:${PATH} \
    CUDA_PATH=/opt/env/lib/python3.12/site-packages/nvidia/cuda_runtime \
    LD_LIBRARY_PATH=/foss/tools/klayout:/foss/tools/xyce/lib:/opt/env/lib/python3.12/site-packages/nvidia/cu12/lib:/opt/env/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/opt/env/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/opt/env/lib/python3.12/site-packages/nvidia/cublas/lib
WORKDIR /work
RUN --mount=type=bind,from=stack,source=/stage/foss,target=/stage/foss \
    --mount=type=bind,from=stack,source=/opt,target=/stage/opt \
    --mount=type=bind,source=voltroll,target=/src/voltroll \
    --mount=type=bind,source=LICENSE,target=/src/LICENSE \
    cp -a /stage/foss / && cp -a /stage/opt/. /opt/ && \
    cp -a /src/voltroll /src/LICENSE /opt/voltroll/ && \
    chmod -R a+rX /opt/voltroll && python3 -m voltroll.doctor
USER 1000:1000
ENTRYPOINT ["/opt/env/bin/python", "-m"]
CMD ["voltroll.doctor"]
