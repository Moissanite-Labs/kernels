# Makefile for Cross-Silicon WD-CSD v5.1 on Apple M1 Max (8K-512K + Live Hybrid DC-Box)
# Zero binaries are placed inside this study directory; compiled binary goes to ../bin/.
#
# Portable telemetry:
#   - Auto-detects m1max_sense_helper if present locally or in a sibling checkout.
#   - Pass SENSE_DIR=/path/to/sense/tests/m1max_portals/m1max_sense_helper to enable live
#     IOReport/AppleSMC counters.
#   - When absent, compiles cleanly with -DHAVE_M1MAX_SENSE=0 (0 warnings) preserving all
#     FP64 certificate audits, split-half wire checks, GPU parity, and CNTVCT_EL0 timings.

CXX := clang++
BIN_DIR ?= ../bin
TARGET := $(BIN_DIR)/wdcsd_v5_1_metal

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

.PHONY: all build selftest verify clean

all: build

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

build: $(TARGET)

$(TARGET): src/wdcsd_v5_1_metal.mm $(SENSE_DEPS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -o $@ src/wdcsd_v5_1_metal.mm $(SENSE_SRCS) $(LDFLAGS)

selftest: build
	$(TARGET) ../bin/dory_l5_real_inputs.bin data selftest

verify:
	./r4.sh

clean:
	rm -f $(TARGET)
