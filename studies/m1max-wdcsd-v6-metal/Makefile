# Makefile for WD-CSD v6 on Apple M1 Max Metal (264 B/cluster + ExactPivot, 8K-512K)
# Zero binaries are placed inside this study directory; compiled binaries go to ../bin/.
#
# Portable telemetry:
#   - Auto-detects m1max_sense_helper if present locally or in a sibling checkout.
#   - Pass SENSE_DIR=/path/to/sense/tests/m1max_portals/m1max_sense_helper to enable live
#     IOReport/AppleSMC counters.
#   - Compiles each telemetry mode to its own mode-tagged binary in $(BIN_DIR) and syncs
#     $(TARGET) by byte comparison (cmp -s), avoiding 1-second timestamp races on macOS
#     GNU Make 3.81 when switching SENSE_DIR back-to-back without make clean.

CXX := clang++
BIN_DIR ?= ../bin
TARGET := $(BIN_DIR)/wdcsd_v6_metal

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
  SENSE_TAG  := sense1
  SENSE_MODE := 1:$(SENSE_DIR)
  CXXFLAGS := $(BASE_CXXFLAGS) -DHAVE_M1MAX_SENSE=1 -I$(SENSE_DIR)
  LDFLAGS  := $(BASE_LDFLAGS) -framework CoreFoundation -framework IOKit -lIOReport
  SENSE_SRCS := $(SENSE_DIR)/m1max_sense.mm
  SENSE_DEPS := $(SENSE_DIR)/m1max_sense.mm $(SENSE_DIR)/m1max_sense.h
else
  SENSE_TAG  := sense0
  SENSE_MODE := 0:none
  CXXFLAGS := $(BASE_CXXFLAGS) -DHAVE_M1MAX_SENSE=0
  LDFLAGS  := $(BASE_LDFLAGS)
  SENSE_SRCS :=
  SENSE_DEPS :=
endif

MODE_HASH := $(shell printf '%s' '$(SENSE_MODE)' | cksum | awk '{print $$1}')
MODE_BIN  := $(BIN_DIR)/wdcsd_v6_metal.$(SENSE_TAG)_$(MODE_HASH)

.PHONY: all build selftest verify clean _sync_target

all: build

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(MODE_BIN): src/wdcsd_v6_metal.mm $(SENSE_DEPS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -o $@ src/wdcsd_v6_metal.mm $(SENSE_SRCS) $(LDFLAGS)

$(TARGET): $(MODE_BIN) _sync_target
	@if ! cmp -s '$(MODE_BIN)' '$@' 2>/dev/null; then cp -f '$(MODE_BIN)' '$@'; fi

build: $(TARGET)

selftest: build
	$(TARGET) ../bin/dory_l5_real_inputs.bin data selftest

verify:
	./r4.sh

clean:
	rm -f $(TARGET) $(BIN_DIR)/wdcsd_v6_metal.sense* $(BIN_DIR)/.wdcsd_v6_sense_mode*
