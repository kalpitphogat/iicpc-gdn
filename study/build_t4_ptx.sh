#!/usr/bin/env bash
# submission/gdnk_t4.cu -> submission/gdnk_t4.ptx for sm_75. Needs nvcc (NVCC=...), here the PyPI package nvidia-cuda-nvcc 13.2.86.
# The PTX version is lowered to 7.0 (CUDA 11), which has every instruction used, so that older drivers accept the file too; ptxas checks it.
set -euo pipefail
cd "$(dirname "$0")/../submission"
NVCC=${NVCC:-nvcc}
$NVCC -std=c++17 -O3 -arch=sm_75 -ptx gdnk_t4.cu -o gdnk_t4.ptx
sed -i 's/^\.version .*/.version 7.0/; /^\/\//d' gdnk_t4.ptx
"${PTXAS:-$(dirname "$(command -v "$NVCC")")/ptxas}" -v -arch=sm_75 gdnk_t4.ptx -o /dev/null 2>&1 | grep -E 'entry|spill|Used|error|warn' || true
