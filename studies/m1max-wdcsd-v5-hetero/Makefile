# Makefile for Wave-5 Milestone 1B: End-to-End Heterogeneous WD-CSD v5 on Apple M1 Max
# Zero binaries are placed inside this study directory; compiled binary goes to ../bin/.
#
# Portable telemetry:
#   - Auto-detects m1max_sense_helper if present locally or in a sibling workspace checkout.
#   - Pass SENSE_DIR=/path/to/sense/tests/m1max_portals/m1max_sense_helper to enable live
#     IOReport/AppleSMC hardware counters from an external checkout of Moissanite-Labs/sense.
#   - If m1max_sense_helper is absent, builds cleanly with -DHAVE_M1MAX_SENSE=0 (0 warnings)
#     preserving full FP64 certificate audits, GPU parity checks, and CNTVCT_EL0 timings.

CXX := clang++
BIN_DIR ?= ../bin
TARGET := $(BIN_DIR)/wdcsd_v5_hetero
BUNDLE := $(BIN_DIR)/dory_l5_real_inputs.bin

ifndef SENSE_DIR
  ifneq ($(wildcard ../m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../m1max_sense_helper
  else ifneq ($(wildcard ../../04_sensors_physical_world/m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../../04_sensors_physical_world/m1max_sense_helper
  else ifneq ($(wildcard ../../../sense/tests/m1max_portals/m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../../../sense/tests/m1max_portals/m1max_sense_helper
  endif
endif

BASE_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fobjc-arc -DACCELERATE_NEW_LAPACK
BASE_LDFLAGS  := -framework Foundation -framework Metal -framework Accelerate

ifneq ($(wildcard $(SENSE_DIR)/m1max_sense.h),)
  CXXFLAGS := $(BASE_CXXFLAGS) -DHAVE_M1MAX_SENSE=1 -I$(SENSE_DIR)
  LDFLAGS  := $(BASE_LDFLAGS) -framework CoreFoundation -framework IOKit -lIOReport
  SENSE_SRCS := $(SENSE_DIR)/m1max_sense.mm
  SENSE_DEPS := $(SENSE_DIR)/m1max_sense.mm $(SENSE_DIR)/m1max_sense.h
else
  CXXFLAGS := $(BASE_CXXFLAGS) -DHAVE_M1MAX_SENSE=0
  LDFLAGS  := $(BASE_LDFLAGS)
  SENSE_SRCS :=
  SENSE_DEPS :=
endif

.PHONY: all build prepare verify clean

all: build

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

build: $(TARGET)

$(TARGET): src/wdcsd_v5_hetero.mm $(SENSE_DEPS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -o $@ src/wdcsd_v5_hetero.mm $(SENSE_SRCS) $(LDFLAGS)

prepare: | $(BIN_DIR)
	python3 src/prepare_dory_l5_kubo_ando.py --out-json data/dory_l5_kubo_ando_cert.json --out-bin $(BUNDLE)

verify:
	./r4.sh

clean:
	rm -f $(TARGET)
