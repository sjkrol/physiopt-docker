# PhysiOpt Docker Setup

A Docker image for running [PhysiOpt](https://github.com/physiopt/physiopt) with full GPU support, including all TRELLIS CUDA extensions compiled at build time.

## Requirements

**Host machine:**
- Linux (Ubuntu 20.04+)
- NVIDIA GPU driver ≥ 525.x (CUDA 12.x-capable)
- [Docker](https://docs.docker.com/engine/install/) (Engine 20.10+)
- [Docker Compose](https://docs.docker.com/compose/install/) (v2)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

**Tested on:** NVIDIA GeForce RTX 5090 (sm_120 / Blackwell)

**GPU compatibility:** The image is built for sm_120 (Blackwell, e.g. RTX 5090/5080). To target a different GPU, set `TORCH_CUDA_ARCH_LIST` at build time (see [Building for a Different GPU](#building-for-a-different-gpu)).

---

## Setup

### 1. Install NVIDIA Container Toolkit (if not already installed)

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 2. Add Docker files to PhysiOpt

Clone PhysiOpt (with submodules) and copy these Docker files into the root of the repository:

```bash
git clone --recursive https://github.com/physiopt/physiopt.git
cd physiopt

# Copy the three files from this repo into the physiopt root:
#   Dockerfile
#   .dockerignore
#   docker-compose.yml
cp /path/to/this/repo/Dockerfile .
cp /path/to/this/repo/.dockerignore .
cp /path/to/this/repo/docker-compose.yml .
```

Your physiopt directory should now look like:
```
physiopt/
  Dockerfile          ← added
  .dockerignore       ← added
  docker-compose.yml  ← added
  requirements.txt
  setup_trellis.sh
  deps/
  src/
  scripts/
  ...
```

### 3. Build the image

> **Warning:** This is a long build. flash-attn may take 30–60+ minutes depending on whether a pre-built wheel is available for your torch/CUDA combination. Subsequent builds reuse cached layers.

```bash
sudo docker compose build
```

The final image is approximately 25–40 GB.

---

## Running

### Headless generation (recommended starting point)

```bash
mkdir -p out/test

sudo docker compose run --rm \
  -v $PWD/out:/workspace/out \
  physiopt \
  python scripts/sample.py --text "a wooden chair" --out_folder /workspace/out/test
```

On first run, TRELLIS model weights (~5–10 GB) are downloaded from HuggingFace to `~/.cache/huggingface` on your host and reused on all subsequent runs.

For image-to-3D:
```bash
sudo docker compose run --rm \
  -v $PWD/out:/workspace/out \
  -v /path/to/your/image.png:/input.png:ro \
  physiopt \
  python scripts/sample.py --image /input.png --out_folder /workspace/out/test
```

### Interactive shell

```bash
sudo docker compose run --rm physiopt bash
```

### TRELLIS viewer (GUI)

Requires a display. Run `xhost +local:docker` on the host first, then uncomment the `DISPLAY` and `/tmp/.X11-unix` lines in `docker-compose.yml`:

```yaml
environment:
  - DISPLAY=${DISPLAY}   # uncomment
volumes:
  - /tmp/.X11-unix:/tmp/.X11-unix  # uncomment
```

Then:
```bash
xhost +local:docker

sudo docker compose run --rm physiopt python scripts/sample_viewer.py
```

### DeepSDF viewer

```bash
sudo docker compose run --rm \
  -v /path/to/deepsdf/models:/workspace/models:ro \
  physiopt \
  python scripts/viewer_deepsdf.py \
    --exp /workspace/models/chairs \
    --ui_config ui_config_deepsdf.yaml
```

---

## Model Weights

TRELLIS weights are downloaded automatically on first run via HuggingFace Hub. They are cached on the host at `~/.cache/huggingface` (or `$HF_HOME` if set) and mounted into the container, so they persist across container runs and rebuilds.

To use a custom cache location:
```bash
export HF_HOME=/mnt/storage/huggingface
sudo docker compose run --rm physiopt python scripts/sample.py --text "a chair" --out_folder /workspace/out/test
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HF_HOME` | `~/.cache/huggingface` | HuggingFace model cache directory on the host |
| `PHYSIOPT_MODELS` | `./models` | Local model weights directory (e.g. DeepSDF snapshots) |
| `PHYSIOPT_OUT` | `./out` | Output directory for generated files |

---

## Building for a Different GPU

Override `TORCH_CUDA_ARCH_LIST` at build time. Common values:

| GPU | Architecture | Value |
|---|---|---|
| RTX 5090 / 5080 (Blackwell) | sm_120 | `12.0` |
| RTX 4090 / 4080 (Ada) | sm_89 | `8.9` |
| RTX 3090 / 3080 (Ampere) | sm_86 | `8.6` |
| A100 (Ampere) | sm_80 | `8.0` |
| RTX 2080 Ti (Turing) | sm_75 | `7.5` |
| Multiple GPUs | — | `"8.0;8.6;8.9"` |

```bash
sudo docker compose build --build-arg TORCH_CUDA_ARCH_LIST="8.6"
```

> **Note:** If targeting a GPU older than sm_120, you can also use CUDA 11.8 + PyTorch 2.4.0 as the base, which has lighter build requirements. The current Dockerfile uses CUDA 12.8 + PyTorch 2.7.0 specifically for Blackwell support.

---

## Cleaning Up

Remove the image and build cache:
```bash
sudo docker rmi physiopt:latest
sudo docker image prune -f
sudo docker builder prune -f
```
