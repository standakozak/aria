#!/usr/bin/env bash
# Build gsplat (2DGS) into the "eval-2dgs" conda environment.
#
# Usage: evaluation/envs/install_2dgs.sh [GSPLAT_DIR] [CONDA_ENV]
#   GSPLAT_DIR  clone location (default: ~/projects/gsplat)
#   CONDA_ENV   conda environment (default: eval-2dgs, created from environment-2dgs.yml)
# Toolchain variables: see toolchain.sh
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/toolchain.sh"
GSPLAT_DIR=$(realpath -m "${1:-$HOME/projects/gsplat}")
ENV_NAME=${2:-eval-2dgs}
GSPLAT_TAG=v1.5.3
PREFIX=$(env_prefix "$ENV_NAME")
PY="$PREFIX/bin/python"

echo "[1/4] Cloning gsplat $GSPLAT_TAG to $GSPLAT_DIR"
[[ -d "$GSPLAT_DIR/.git" ]] || git clone https://github.com/nerfstudio-project/gsplat.git "$GSPLAT_DIR"
git -C "$GSPLAT_DIR" fetch --tags -q
git -C "$GSPLAT_DIR" checkout -q "$GSPLAT_TAG"
git -C "$GSPLAT_DIR" submodule update --init --recursive

CONSTRAINTS=$(mktemp)
trap 'rm -f "$CONSTRAINTS"' EXIT
torch_constraints "$PY" "$CONSTRAINTS"

echo "[2/4] Building gsplat CUDA kernels (takes several minutes)"
"$PY" -m pip install --no-build-isolation -c "$CONSTRAINTS" "$GSPLAT_DIR"

echo "[3/4] Installing the requirements of the gsplat examples"
"$PY" -m pip install --no-build-isolation -c "$CONSTRAINTS" -r "$GSPLAT_DIR/examples/requirements.txt"

echo "[4/4] Writing conda activation hooks"
write_toolchain_hooks "$PREFIX" eval-2dgs

cd "$GSPLAT_DIR/examples"
"$PY" -c "import torch, gsplat; from gsplat.rendering import rasterization_2dgs; import fused_ssim, pycolmap, nerfview; print('gsplat', gsplat.__version__, 'ready, CUDA:', torch.cuda.is_available())"
