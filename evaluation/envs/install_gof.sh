#!/usr/bin/env bash
# Build Gaussian Opacity Fields (CUDA rasterizer, simple-knn, tetra-triangulation) into the "eval-gof" environment.
#
# Usage: evaluation/envs/install_gof.sh [GOF_DIR] [CONDA_ENV]
#   GOF_DIR    clone location (default: ~/projects/gaussian-opacity-fields)
#   CONDA_ENV  conda environment (default: eval-gof, created from environment-gof.yml)
# Toolchain variables: see toolchain.sh
#
# The upstream README targets torch 1.12 + CUDA 11.3; here torch 2.8 + CUDA 12.8 is used.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/toolchain.sh"
GOF_DIR=$(realpath -m "${1:-$HOME/projects/gaussian-opacity-fields}")
ENV_NAME=${2:-eval-gof}
GOF_COMMIT=5245b20
PREFIX=$(env_prefix "$ENV_NAME")
PY="$PREFIX/bin/python"
export PATH="$PREFIX/bin:$PATH"   # conda cmake/make
export CONDA_PREFIX="$PREFIX"     # used by the tetra-triangulation CMakeLists

echo "[1/5] Cloning GOF ($GOF_COMMIT) to $GOF_DIR"
[[ -d "$GOF_DIR/.git" ]] || git clone https://github.com/autonomousvision/gaussian-opacity-fields.git "$GOF_DIR"
git -C "$GOF_DIR" checkout -q "$GOF_COMMIT"
git -C "$GOF_DIR" submodule update --init --recursive

CONSTRAINTS=$(mktemp)
trap 'rm -f "$CONSTRAINTS"' EXIT
torch_constraints "$PY" "$CONSTRAINTS"

echo "[2/5] Building diff-gaussian-rasterization (GOF fork)"
"$PY" -m pip install --no-build-isolation -c "$CONSTRAINTS" "$GOF_DIR/submodules/diff-gaussian-rasterization"

echo "[3/5] Building simple-knn"
# FLT_MAX is used without including <cfloat>, which newer toolchains reject
grep -q "#include <cfloat>" "$GOF_DIR/submodules/simple-knn/simple_knn.cu" ||
    sed -i '1i #include <cfloat>' "$GOF_DIR/submodules/simple-knn/simple_knn.cu"
"$PY" -m pip install --no-build-isolation -c "$CONSTRAINTS" "$GOF_DIR/submodules/simple-knn"

echo "[4/5] Building tetra-triangulation (CGAL)"
TORCH_CMAKE=$("$PY" -c "import torch; print(torch.utils.cmake_prefix_path)")
cd "$GOF_DIR/submodules/tetra-triangulation"
# FindTorch.cmake hard-codes the pre-C++11 string ABI; torch >= 2.7 wheels use the C++11 ABI
TORCH_ABI=$("$PY" -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
sed -i "s/-D_GLIBCXX_USE_CXX11_ABI=[01]/-D_GLIBCXX_USE_CXX11_ABI=$TORCH_ABI/" cmake/FindTorch.cmake
rm -rf CMakeCache.txt CMakeFiles
# CMAKE_POLICY_VERSION_MINIMUM: the fetched pybind11 2.9.2 declares a CMake version that CMake 4 rejects
cmake . -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$PREFIX"-DPython_EXECUTABLE="$PY" -DPYTHON_EXECUTABLE="$PY" \
    -DCMAKE_CUDA_ARCHITECTURES="${TORCH_CUDA_ARCH_LIST//./}" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX"
make -j"$MAX_JOBS"
"$PY" -m pip install --no-build-isolation -c "$CONSTRAINTS" -e .

echo "[5/5] Writing conda activation hooks"
write_toolchain_hooks "$PREFIX" eval-gof

cd "$GOF_DIR"
"$PY" -c "import torch, diff_gaussian_rasterization, simple_knn._C, tetranerf.utils.extension; print('GOF ready, CUDA:', torch.cuda.is_available())"
