#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$2" in
    depth) files=(dispatcher.cu) ;;
    profile_run|quality) files=(project.cu) ;;
    *) files=(*.cu) ;;
esac
extra=()
case "${3:-}" in pairs|final|lookup) extra=(-DPAIR_TABLE) ;; esac
nvcc -O3 "${extra[@]}" -arch=sm_86 -Xcompiler -Wall,-Wextra,-Werror,-Wconversion,-fPIC -Wconversion -Werror all-warnings -std=c++17 --shared "${files[@]}" -o "$1"
