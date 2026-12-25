# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0

NVCC ?= nvcc
PY ?= python3
HEADERS ?= dory2_tensor_shapes.json
GPU_OUT ?= /tmp/dory2-sm86-bench.json

.PHONY: all build test-asan test-cpu test-gpu clean

all: build

libdory2_w4a16_sm86.so: dory2_w4a16_gemv_sm86.cu
	$(NVCC) -O3 -arch=sm_86 --shared -Xcompiler -fPIC -Xptxas -v $< -o $@ 2> ptxas_sm86.log

libsuffix_draft.so: suffix_draft.c
	$(CC) -O3 -Wall -Wextra -Werror -std=c11 -shared -fPIC $< -lm -o $@

build: libdory2_w4a16_sm86.so libsuffix_draft.so

test-asan: suffix_draft.c test_suffix_draft_asan.c
	@set -eu; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror -std=c11 $^ -lm -o "$$dir/test_suffix_draft"; \
	"$$dir/test_suffix_draft"

test-cpu: libsuffix_draft.so test-asan
	@set -eu; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1; \
	$(PY) -I -B verify_cpu_r4.py --headers $(HEADERS) --out-r4 "$$dir/default.json"; \
	$(PY) -I -O -B verify_cpu_r4.py --headers $(HEADERS) --out-r4 "$$dir/optimized.json"; \
	$(PY) -I -B -W error verify_cpu_r4.py --headers $(HEADERS) --out-r4 "$$dir/warnings.json"; \
	cmp "$$dir/default.json" "$$dir/optimized.json"; \
	cmp "$$dir/default.json" "$$dir/warnings.json"; \
	printf '%s\n' 'CPU reports match in all three modes.'

test-gpu: build
	TRITON_DEFAULT_FP_FUSION=1 $(PY) -I -B bench_gpu_sm86.py --out "$(GPU_OUT)"

clean:
	rm -f libdory2_w4a16_sm86.so libsuffix_draft.so ptxas_sm86.log
