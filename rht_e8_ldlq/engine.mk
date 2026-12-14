# Standalone make -f engine.mk or include this file in the study Makefile.
E8_ROOT ?= ../..
E8_CPU := $(E8_ROOT)/cpu/e8
ENG_FLAGS := -std=c11 -O3 -Wall -Wextra -Werror -pthread -ffp-contract=off -fPIC -I$(E8_ROOT)/include -I$(E8_CPU)
ENG_INPUTS := $(E8_CPU)/gemv.c $(E8_CPU)/simd.h $(E8_CPU)/baselines.c $(E8_CPU)/baselines.h $(E8_ROOT)/include/e8_gemv.h
PYTHON ?= python3
ENG_PY := $(PYTHON) -I -B
ENG_SAN := -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g
export CUDA_VISIBLE_DEVICES :=

build/engine.so build/engine_san.so: engine.c $(ENG_INPUTS)
	mkdir -p build
	$(CC) $(ENG_FLAGS) $(SAN) -c $(E8_CPU)/gemv.c -o $@.gemv.o
	$(CC) $(ENG_FLAGS) $(SAN) -march=native -c $(E8_CPU)/baselines.c -o $@.base.o
	$(CC) $(ENG_FLAGS) $(SAN) -march=native -shared engine.c $@.gemv.o $@.base.o -lm -o $@
build/engine_san.so: SAN = $(ENG_SAN)

build/engine_mut%.so: build/engine_mut%.c build/engine.so
	$(CC) $(ENG_FLAGS) -march=native -shared $< build/engine.so.gemv.o build/engine.so.base.o -lm -o $@

.PHONY: engine-sanitize engine-check engine-mutants engine-time
engine-sanitize: build/engine_san.so
	ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=8:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) $(ENG_PY) engine.py --sanitize
engine-check: build/engine.so
	$(ENG_PY) engine.py --check
engine-mutants: build/engine.so
	$(ENG_PY) engine_mutants.py
engine-time: build/engine.so
	$(ENG_PY) engine.py --time

.PHONY: engine-loaded engine-fixed engine-report
engine-loaded: build/engine.so
	$(ENG_PY) engine.py --time --loaded
engine-fixed: build/engine.so build/engine_san.so
	$(ENG_PY) engine.py --check --loaded
	ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=8:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) $(ENG_PY) engine.py --sanitize --loaded
engine-report:
	$(ENG_PY) engine_report.py

.PHONY: engine-stall
engine-stall: build/engine.so
	$(ENG_PY) engine_stall.py
