# syntax=docker/dockerfile:1
# Default: docker build -t eager4d:offline .
# GPU worker: bash docker/build-gpu.sh (builds the two pinned local bases first).
ARG SIM_IMAGE=localhost/eager4d-sim:6c466be
ARG SCORER_IMAGE=localhost/eager4d-scorer:6c466be

FROM python:3.12-slim-bookworm AS offline
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GIT_OPTIONAL_LOCKS=0
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates ffmpeg git \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 eager
WORKDIR /opt/eager4d
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check

# Cache public submodules separately from the application. No host .git or API keys.
COPY .gitmodules ./
COPY docker/init_sources.py ./docker/
COPY eager4d/backbone/reconstruction/upstream.py ./eager4d/backbone/reconstruction/
COPY eager4d/backbone/tool/common.py ./eager4d/backbone/tool/
RUN python -m docker.init_sources

COPY LICENSE THIRD_PARTY.md ./
COPY configs/ ./configs/
COPY examples/ ./examples/
COPY eager4d/ ./eager4d/
COPY tests/ ./tests/
RUN mkdir runs data checkpoints && chown 10001:10001 . runs \
    && git config --system --add safe.directory /opt/eager4d/third_party/4DCodeBench \
    && git config --system --add safe.directory /opt/eager4d/third_party/dream-rsi
USER 10001:10001
RUN python -m eager4d verify
CMD ["python", "-m", "eager4d", "demo"]

# The upstream simulation image uses a relocatable CPython and its own venv.
FROM ${SIM_IMAGE} AS simulation
RUN /opt/venv/bin/python -m pip install --no-cache-dir numpy==2.3.1 opencv-python-headless==4.11.0.86

FROM node:22-bookworm-slim AS cli
RUN npm install --prefix /opt/cli --global @openai/codex@0.177.4 \
    && cp /usr/local/bin/node /opt/cli/bin/ && /opt/cli/bin/codex --version

FROM ${SCORER_IMAGE} AS gpu
USER root
ENTRYPOINT []
WORKDIR /opt/eager4d
# Keep the scorer's compiled CUDA extensions and interpreter together.
RUN python -m pip install --no-cache-dir scikit-image==0.25.2 imageio==2.38.1 \
    && ln -s "$(python -c 'import sys; print(sys.prefix)')" /opt/scorer \
    && apt-get update && apt-get install -y --no-install-recommends \
       bubblewrap procps ripgrep git ffmpeg ca-certificates libegl1 libgles2 libglib2.0-0 \
       libsm6 libxext6 libxrender1 libxkbcommon0 libxkbcommon-x11-0 libxfixes3 libxi6 \
       libxxf86vm1 libxcursor1 libxinerama1 libxrandr2 libvulkan1 libglx-mesa0 \
       mesa-vulkan-drivers imagemagick libatomic1 libsqlite3-0 libffi8 libexpat1 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 eager
COPY --from=cli /opt/cli/ /opt/cli/
COPY --from=simulation /opt/blender/ /opt/blender/
# One self-contained prefix keeps the simulator inside the existing Landlock allowlist.
COPY --from=simulation /opt/python/ /opt/reconstruction/
COPY --from=simulation /opt/venv/lib/python3.13/site-packages/ /opt/reconstruction/lib/python3.13/site-packages/
COPY --from=offline /usr/local/ /opt/controller/
COPY --from=offline /opt/eager4d/ ./
COPY docker/gpu_check.py ./docker/
ENV PATH="/opt/controller/bin:/opt/cli/bin:/opt/blender:${PATH}" \
    PYTHONPATH="" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display HOME=/home/eager
RUN echo /opt/controller/lib > /etc/ld.so.conf.d/eager4d.conf && ldconfig \
    && ln -sf python3.13 /opt/reconstruction/bin/python \
    && ln -s /usr/bin/ffmpeg /usr/bin/ffprobe /opt/reconstruction/bin/ \
    && git config --system --add safe.directory /opt/eager4d/third_party/4DCodeBench \
    && git config --system --add safe.directory /opt/eager4d/third_party/dream-rsi \
    && chown 10001:10001 runs
USER 10001:10001
RUN python -m eager4d verify && codex --version && bwrap --version && blender --version \
    && /opt/controller/bin/python -c 'import cv2, numpy, PIL, ssl, sqlite3' \
    && /opt/reconstruction/bin/python -c 'import torch, cv2, numpy, scipy, trimesh, warp, taichi' \
    && /opt/scorer/bin/python -c 'import torch, numpy, skimage, imageio, cv2' \
    && command -v scorer-vdb
CMD ["python", "-m", "docker.gpu_check"]

# BuildKit skips the CUDA stages unless the GPU worker is explicitly selected.
FROM offline AS release
