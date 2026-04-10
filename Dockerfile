# =============================================================================
# PhysiOpt — Docker image
# Base: CUDA 12.8 + cuDNN 9 on Ubuntu 22.04
# Target GPU: RTX 5090 (sm_120 / Blackwell)
#   PyTorch 2.7.0 is the first release with full native sm_120 support.
#   Its extension builder knows sm_120, so custom extensions compile natively.
# =============================================================================

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

# ---------------------------------------------------------------------------
# Build arguments
# ---------------------------------------------------------------------------
ARG TORCH_CUDA_ARCH_LIST="12.0"

# ---------------------------------------------------------------------------
# CUDA environment — expose toolkit to build tools and Python extensions
# ---------------------------------------------------------------------------
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"
# Expose libcuda.so stub so extensions can link against it during docker build.
# At runtime the real libcuda.so is injected by nvidia-container-toolkit.
ENV LIBRARY_PATH="${CUDA_HOME}/lib64/stubs:${LIBRARY_PATH}"
# Propagate arch list so all pip-compiled extensions pick it up
ENV TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"

# Avoid interactive tzdata prompt during apt installs
ENV DEBIAN_FRONTEND=noninteractive

# ---------------------------------------------------------------------------
# Phase 1 — System packages
# OpenGL / X11 libs are required by Polyscope (GUI viewer).
# They add negligible size and let you optionally forward a display at runtime.
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    git \
    curl \
    wget \
    cmake \
    ninja-build \
    build-essential \
    pkg-config \
    # Python
    python3.10 \
    python3.10-dev \
    python3-pip \
    # OpenGL / X11 / EGL for Polyscope GUI and nvdiffrast
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    libegl1-mesa-dev \
    libgles2-mesa-dev \
    libglfw3-dev \
    libxi-dev \
    libxrandr-dev \
    libxinerama-dev \
    libxcursor-dev \
    libxext-dev \
    libx11-dev \
    # Misc build deps
    libopenblas-dev \
    liblapack-dev \
    libeigen3-dev \
    libboost-dev \
    && rm -rf /var/lib/apt/lists/*

# Make python3.10 / pip3.10 the defaults
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
 && update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# ---------------------------------------------------------------------------
# Phase 2 — Python bootstrap
# ---------------------------------------------------------------------------
RUN pip install --upgrade pip setuptools wheel

# ---------------------------------------------------------------------------
# Phase 3 — PyTorch 2.7.0 + cu128  (large layer, cache-friendly)
# PyTorch 2.7.0 is the first release with full native Blackwell (sm_120) support.
# ---------------------------------------------------------------------------
RUN pip install \
    torch==2.7.0 \
    torchvision==0.22.0 \
    torchaudio==2.7.0 \
    --index-url https://download.pytorch.org/whl/cu128

# ---------------------------------------------------------------------------
# Phase 4 — TRELLIS base Python dependencies
# ---------------------------------------------------------------------------
# Ubuntu 22.04 ships blinker 1.4 as a system-managed package. pip refuses to
# uninstall system packages, so we replace it with a pip-managed copy first.
RUN pip install --ignore-installed blinker

RUN pip install \
    pillow \
    imageio \
    imageio-ffmpeg \
    tqdm \
    easydict \
    opencv-python-headless \
    scipy \
    rembg \
    onnxruntime \
    trimesh \
    open3d \
    xatlas \
    pyvista \
    pymeshfix \
    igraph \
    transformers \
    psutil

RUN pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

# ---------------------------------------------------------------------------
# Phase 5 — xformers (pre-built cu128 wheel, must match torch 2.7.0+cu128)
# ---------------------------------------------------------------------------
RUN pip install xformers==0.0.30 --index-url https://download.pytorch.org/whl/cu128

# ---------------------------------------------------------------------------
# Phase 6 — TRELLIS CUDA extensions compiled from source
# Each in its own RUN layer so Docker cache is granular.
# ---------------------------------------------------------------------------

# 6a. nvdiffrast
RUN git clone https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast \
 && pip install /tmp/extensions/nvdiffrast --no-build-isolation \
 && rm -rf /tmp/extensions/nvdiffrast

# 6b. diffoctreerast
RUN git clone --recurse-submodules https://github.com/JeffreyXiang/diffoctreerast.git /tmp/extensions/diffoctreerast \
 && pip install /tmp/extensions/diffoctreerast --no-build-isolation \
 && rm -rf /tmp/extensions/diffoctreerast

# 6c. mip-splatting diff-gaussian-rasterization
RUN git clone https://github.com/autonomousvision/mip-splatting.git /tmp/extensions/mip-splatting \
 && pip install /tmp/extensions/mip-splatting/submodules/diff-gaussian-rasterization/ --no-build-isolation \
 && rm -rf /tmp/extensions/mip-splatting

# 6d. spconv + kaolin (pre-built wheels, no compilation)
# spconv-cu120 is the latest available variant; CUDA 12.x runtime is backwards
# compatible so it loads fine under CUDA 12.8.
RUN pip install spconv-cu120
RUN pip install kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.0_cu128.html

# ---------------------------------------------------------------------------
# Phase 7 — vox2seq  (copy from repo before the main COPY to keep this layer
#            cached when only src/ changes)
# ---------------------------------------------------------------------------
COPY deps/trellis-physiopt/extensions/vox2seq /tmp/extensions/vox2seq
RUN pip install /tmp/extensions/vox2seq --no-build-isolation \
 && rm -rf /tmp/extensions/vox2seq

# ---------------------------------------------------------------------------
# Phase 8 — flash-attn  (slowest step — isolated layer)
#   MAX_JOBS=4 limits parallel compilation to avoid OOM on machines with
#   limited RAM. Increase if your build machine has ≥ 64 GB RAM.
# ---------------------------------------------------------------------------
RUN MAX_JOBS=4 pip install flash-attn --no-build-isolation

# ---------------------------------------------------------------------------
# Phase 9 — PhysiOpt-specific Python dependencies
# ---------------------------------------------------------------------------
RUN pip install \
    PyMCubes \
    rtree \
    "dataclass_wizard[yaml]"

# Pinned git dependencies from requirements.txt
RUN pip install \
    git+https://github.com/clementjambon/torch-fem@7549325050061172718e5fd7250e8e053bb56c0c \
    git+https://github.com/clementjambon/ps-py-plus.git@2438d064eeb46663b6c5e60122c297bb39b9a327 \
    git+https://github.com/clementjambon/deepdish.git@757fb06dfba0ced4cd25d48954131824e080222d \
    git+https://github.com/clementjambon/ps-utils.git@49f7ef74171c576d20a8de3192710f313a29aa61

# cuda-python: uses host driver's libcuda.so (injected by nvidia-container-toolkit
# at runtime) — requires host GPU driver ≥ 525.x (CUDA 12.x-capable driver).
# cupy-cuda12x: explicit CUDA 12.x variant matching the container's CUDA 12.8.
RUN pip install \
    "cuda-python==12.8.0" \
    cupy-cuda12x

# torch-scatter from PyG pre-built wheel for torch 2.7.0 + cu128
RUN pip install torch-scatter \
    -f https://data.pyg.org/whl/torch-2.7.0+cu128.html

# ---------------------------------------------------------------------------
# Phase 10 — Copy repo and install editable packages
# ---------------------------------------------------------------------------
WORKDIR /workspace
COPY . /workspace

RUN pip install -e deps/trellis-physiopt
RUN pip install -e .

# Create a conventional mount point for model weights
RUN mkdir -p /workspace/models

# ---------------------------------------------------------------------------
# Runtime defaults
# ---------------------------------------------------------------------------
# NVIDIA_VISIBLE_DEVICES and NVIDIA_DRIVER_CAPABILITIES are set automatically
# by nvidia-container-toolkit when --gpus is passed to docker run.
# For GUI use, pass -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix at
# docker run time (and run `xhost +local:docker` on the host first).

CMD ["bash"]
