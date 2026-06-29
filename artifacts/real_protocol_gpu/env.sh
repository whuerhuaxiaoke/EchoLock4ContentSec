#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export PATH="$CUDA_HOME/bin:$PWD/.uv-bin:$PATH"
export CPATH="<PYTHON_INCLUDE_DIR>:${CPATH:-}"
export CFLAGS="-I<PYTHON_INCLUDE_DIR> ${CFLAGS:-}"
export HF_HOME="$PWD/.cache/huggingface"
export XDG_CACHE_HOME="$PWD/.cache"
export UV_CACHE_DIR="$PWD/.uv-cache"
