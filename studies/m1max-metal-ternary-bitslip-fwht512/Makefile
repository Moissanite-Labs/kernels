# Makefile for Clean-Room Apple7 Metal Ternary Bit-Slip + 5-Trits/Byte + FWHT-512 Study
# Zero binaries or build stamps are placed inside this study directory; artifacts go to ../bin/.
#
# Portable telemetry:
#   - Auto-detects m1max_sense_helper if present locally or in a sibling checkout.
#   - Pass SENSE_DIR=/path/to/m1max_sense_helper to enable live 120 Hz IOReport
#     (AMC DCS DRAM bytes, GPU Energy, GPUPH P6 residency) and Tick-2 AppleSMC telemetry.
#   - Pass SENSE_DIR=/nonexistent to build standalone Metal mode (-DHAVE_M1MAX_SENSE=0, 0 warnings),
#     preserving all exact proofs, 128-prompt parity, 13-byte poison checks, and Metal timings.
#   - Parse-time mode check in $(BIN_DIR) guarantees automatic rebuild on rapid mode switches
#     without make clean or sleep (immune to GNU Make 3.81 1-second mtime resolution).

CXX := clang++
BIN_DIR ?= ../bin
TARGET := $(BIN_DIR)/metal_ternary_bitslip_fwht512

ifndef SENSE_DIR
  ifneq ($(wildcard ../m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../m1max_sense_helper
  else ifneq ($(wildcard ../../04_sensors_physical_world/m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../../04_sensors_physical_world/m1max_sense_helper
  else ifneq ($(wildcard ../../../sense/tests/m1max_portals/m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../../../sense/tests/m1max_portals/m1max_sense_helper
  endif
endif

BASE_CXXFLAGS := -std=c++17 -O3 -mcpu=apple-m1 -fobjc-arc -Wall -Wextra -Werror
BASE_LDFLAGS  := -framework Foundation -framework Metal

ifneq ($(and $(SENSE_DIR),$(wildcard $(SENSE_DIR)/m1max_sense.h),$(wildcard $(SENSE_DIR)/m1max_sense.mm)),)
  HAVE_SENSE := 1
  CXXFLAGS := $(BASE_CXXFLAGS) -DHAVE_M1MAX_SENSE=1 -I$(SENSE_DIR)
  LDFLAGS  := $(BASE_LDFLAGS) -framework CoreFoundation -framework IOKit
  SENSE_SRCS := $(SENSE_DIR)/m1max_sense.mm
  SENSE_DEPS := $(SENSE_DIR)/m1max_sense.mm $(SENSE_DIR)/m1max_sense.h
  MODE_KEY := sense_1_$(subst /,_,$(subst ..,up,$(SENSE_DIR)))
else
  HAVE_SENSE := 0
  CXXFLAGS := $(BASE_CXXFLAGS) -DHAVE_M1MAX_SENSE=0
  LDFLAGS  := $(BASE_LDFLAGS)
  SENSE_SRCS :=
  SENSE_DEPS :=
  MODE_KEY := sense_0
endif

MODE_FILE := $(BIN_DIR)/.metal_ternary_bitslip_fwht512.mode
PREV_MODE := $(strip $(shell cat $(MODE_FILE) 2>/dev/null))
ifneq ($(PREV_MODE),$(MODE_KEY))
  MODE_FORCE := .force_mode_rebuild
else
  MODE_FORCE :=
endif

.PHONY: all build selftest verify clean .force_mode_rebuild

all: build

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

.force_mode_rebuild: ;

build: $(TARGET)

$(TARGET): src/metal_ternary_bitslip_fwht512.mm $(SENSE_DEPS) $(MODE_FORCE) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -o $@ src/metal_ternary_bitslip_fwht512.mm $(SENSE_SRCS) $(LDFLAGS)
	@printf '%s\n' '$(MODE_KEY)' > $(MODE_FILE)

selftest: build
	$(TARGET) data selftest

verify:
	./r4.sh

clean:
	rm -f $(TARGET) $(MODE_FILE)
