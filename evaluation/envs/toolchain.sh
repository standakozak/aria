# Shared CUDA toolchain settings for the evaluation install scripts (sourced, not executed).
#
# Override with environment variables:
#   CUDA_HOME             CUDA 12.8 toolkit matching PyTorch cu128 (default: /usr, Lambda Stack)
#   CC / CXX              host compiler supported by CUDA 12.8 (default: gcc-11 / g++-11)
#   TORCH_CUDA_ARCH_LIST  GPU architecture (default: 8.9 = RTX 4090)

export CUDA_HOME=${CUDA_HOME:-/usr}
export CC=${CC:-/usr/bin/gcc-11}
export CXX=${CXX:-/usr/bin/g++-11}
export CUDAHOSTCXX=$CXX
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}
export MAX_JOBS=${MAX_JOBS:-16}
"$CUDA_HOME/bin/nvcc" --version | grep -q "release 12.8" || { echo "CUDA_HOME=$CUDA_HOME is not CUDA 12.8"; exit 1; }

CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")

# env_prefix <name>: path of a conda environment, exits if it does not exist
env_prefix() {
    local prefix="$CONDA_BASE/envs/$1"
    [[ -x "$prefix/bin/python" ]] || { echo "Conda environment not found: $prefix"; exit 1; }
    echo "$prefix"
}

# torch_constraints <python> <file>: pin torch/numpy so that pip never replaces them
torch_constraints() {
    "$1" -m pip freeze | grep -iE "^(torch|torchvision|numpy)==" > "$2"
}

# write_toolchain_hooks <prefix> <tag>: export the toolchain on "conda activate" (for JIT builds)
write_toolchain_hooks() {
    local prefix=$1 tag=$2
    mkdir -p "$prefix/etc/conda/activate.d" "$prefix/etc/conda/deactivate.d"
    cat > "$prefix/etc/conda/activate.d/$tag.sh" <<EOF
# CUDA toolchain for JIT builds (written by aria/evaluation/envs)
for _v in CUDA_HOME CC CXX CUDAHOSTCXX TORCH_CUDA_ARCH_LIST; do
  eval "export _EVAL_OLD_\${_v}=\"\\\${\${_v}-__unset__}\""
done
export CUDA_HOME=$CUDA_HOME
export CC=$CC
export CXX=$CXX
export CUDAHOSTCXX=$CXX
export TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST"
EOF
    cat > "$prefix/etc/conda/deactivate.d/$tag.sh" <<'EOF'
for _v in CUDA_HOME CC CXX CUDAHOSTCXX TORCH_CUDA_ARCH_LIST; do
  eval "_old=\"\${_EVAL_OLD_${_v}}\""
  if [ "$_old" = "__unset__" ]; then unset "$_v"; else export "$_v=$_old"; fi
  unset "_EVAL_OLD_${_v}"
done
unset _v _old
EOF
}
