#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $2 == columns ]]; then
    for unit in *.cu; do
        nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler -Wall,-Wextra,-Werror,-Wconversion -Werror all-warnings -c "$unit" -o "$1.o"
        echo "compiled $unit"
    done
fi
flags=()
if [[ $2 == columns && ${3:-} == bf16 ]]; then flags=(-DUNIFORM_TREE); fi
src=project.cu
case "$2" in language) src=dispatcher.cu ;; ssclv|columns) src="chunk.cu chunk_gemv_bf16.cu" ;; esac
nvcc "${flags[@]}" -arch=sm_86 -std=c++17 -O3 --shared -Xcompiler=-Wall,-Wextra,-Werror,-Wconversion,-fPIC -Werror all-warnings $src -o "$1"
