FROM nvcr.io/nvidia/pytorch:25.04-py3

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    build-essential \
    cmake \
    pkg-config \
    ffmpeg \
    libegl1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

ENV PATH="/root/.local/bin:${PATH}"

# Build-time uv settings.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_LINK_MODE=copy
ENV UV_COMPILE_BYTECODE=1
ENV UV_CACHE_DIR=/tmp/uv-cache

# Runtime cache locations.
# /le-wm will be bind-mounted from:
# /data/engs-a2i/catz0908/le-wm
ENV XDG_CACHE_HOME=/le-wm/.cache
ENV HF_HOME=/le-wm/.cache/huggingface
ENV HUGGINGFACE_HUB_CACHE=/le-wm/.cache/huggingface
ENV TRANSFORMERS_CACHE=/le-wm/.cache/huggingface
ENV HF_DATASETS_CACHE=/le-wm/.cache/huggingface
ENV TORCH_HOME=/le-wm/.cache/torch
ENV TMPDIR=/le-wm/.cache/tmp
ENV STABLEWM_HOME=/le-wm/.stable-wm

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV HYDRA_FULL_ERROR=1

RUN mkdir -p /le-wm

# Clone only for build context / reproducibility.
# Your real repo will be bind-mounted over /le-wm at runtime.
RUN git clone https://github.com/lucas-maes/le-wm.git /opt/le-wm-src

WORKDIR /opt/le-wm-src

RUN uv --version

RUN uv python install 3.10

RUN uv venv --python=3.10 /opt/le-wm-venv

# Keep older tooling in case gym==0.21 is still pulled indirectly.
# With [train] only, it should not hit box2d-py/gymnasium[all].
RUN uv pip install --python /opt/le-wm-venv/bin/python \
    "pip<24" \
    "setuptools==65.5.0" \
    "wheel<0.40"

# Install only training dependencies, not environment dependencies.
RUN uv pip install --python /opt/le-wm-venv/bin/python \
    "stable-worldmodel[train]"

RUN uv cache clean && rm -rf /tmp/uv-cache

ENV VIRTUAL_ENV=/opt/le-wm-venv
ENV PATH="/opt/le-wm-venv/bin:${PATH}"

# Runtime uv cache goes to the bind-mounted repo.
ENV UV_CACHE_DIR=/le-wm/.cache/uv

WORKDIR /le-wm

CMD ["/bin/bash"]