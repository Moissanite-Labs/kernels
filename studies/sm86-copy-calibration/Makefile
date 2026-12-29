# SPDX-License-Identifier: Apache-2.0
PYTHON ?= python3
NVCC ?= nvcc
BUILD ?= build
CUDA_FLAGS := -std=c++20 -arch=compute_86 -code=sm_86 -O3
SHARDS := 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
MAIN_CPP := $(addprefix $(BUILD)/step0b/k,$(addsuffix .cu,$(SHARDS)))
ISO_CPP := $(addprefix $(BUILD)/isolation/k,$(addsuffix .cu,$(SHARDS)))
MAIN_OBJ := $(MAIN_CPP:.cu=.o)
ISO_OBJ := $(ISO_CPP:.cu=.o)
MODEL := $(wildcard dial_compiler_suite/*.py) dial_compiler_suite/copy_engine_probes.csv

.PHONY: replay verify-cpp cuda audit
replay:
	$(PYTHON) -I -B verify_replay.py

verify-cpp: $(BUILD)/verify_predictions
	$(PYTHON) -I -B verify_replay.py --cpp $(BUILD)/verify_predictions

cuda: $(BUILD)/step0/sm86_calibrator $(BUILD)/step0/wait_control $(BUILD)/step0/programs.txt \
      $(BUILD)/step0b/benchmark $(BUILD)/isolation/benchmark

audit: $(BUILD)/step0b/benchmark $(BUILD)/isolation/benchmark
	$(PYTHON) -I -B step0b/audit.py $(BUILD)/step0b/benchmark
	$(PYTHON) -I -B step0b/isolation/check_code.py $(BUILD)/isolation/benchmark

$(BUILD)/verify_predictions: verify_predictions.cpp dial_compiler_suite/dial_verifier.hpp
	mkdir -p $(@D)
	$(CXX) -std=c++20 -O3 -Wall -Wextra -Werror $< -o $@

$(BUILD)/step0/sm86_calibrator: step0/sm86_calibrator.cu
	mkdir -p $(@D)
	$(NVCC) $(CUDA_FLAGS) $< -o $@

$(BUILD)/step0/wait_control: step0/wait_control.cu step0/sm86_calibrator.cu
	mkdir -p $(@D)
	$(NVCC) $(CUDA_FLAGS) $< -o $@

$(BUILD)/step0/programs.txt: step0/make_programs.py $(MODEL)
	mkdir -p $(@D)
	$(PYTHON) -I -B $< $@

$(MAIN_CPP) $(BUILD)/step0b/registry.inc &: step0b/generate.py step0b/programs.csv $(MODEL)
	$(PYTHON) -I -B $< $(BUILD)/step0b

$(ISO_CPP) $(BUILD)/isolation/registry.inc &: step0b/isolation/diagnose.py step0b/generate.py $(MODEL)
	$(PYTHON) -I -B $< $(BUILD)/isolation

$(BUILD)/step0b/k%.o: $(BUILD)/step0b/k%.cu step0b/warp.cuh
	$(NVCC) $(CUDA_FLAGS) -Istep0b -c $< -o $@

$(BUILD)/isolation/k%.o: $(BUILD)/isolation/k%.cu step0b/isolation/warp.cuh
	$(NVCC) $(CUDA_FLAGS) -Istep0b/isolation -c $< -o $@

$(BUILD)/step0b/benchmark: step0b/benchmark.cu step0b/warp.cuh $(BUILD)/step0b/registry.inc $(MAIN_OBJ)
	$(NVCC) $(CUDA_FLAGS) -I$(@D) $< $(MAIN_OBJ) -o $@

$(BUILD)/isolation/benchmark: step0b/isolation/benchmark.cu step0b/isolation/warp.cuh $(BUILD)/isolation/registry.inc $(ISO_OBJ)
	$(NVCC) $(CUDA_FLAGS) -I$(@D) $< $(ISO_OBJ) -o $@
