CXX := clang++
CXXFLAGS := -std=c++17 -O2 -mcpu=apple-m1 -fobjc-arc -Wall -Wextra -Werror
LDFLAGS := -framework Metal -framework Foundation -framework Accelerate

# Optional m1max_sense_helper auto-detection.
# Pass SENSE_DIR=/path/to/sense/tests/m1max_portals/m1max_sense_helper to enable live V020 IOReport counters.
ifndef SENSE_DIR
  ifneq ($(wildcard ../m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../m1max_sense_helper
  else ifneq ($(wildcard ../../../04_sensors_physical_world/m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../../../04_sensors_physical_world/m1max_sense_helper
  else ifneq ($(wildcard ../../../../sense/tests/m1max_portals/m1max_sense_helper/m1max_sense.h),)
    SENSE_DIR := ../../../../sense/tests/m1max_portals/m1max_sense_helper
  endif
endif

ifneq ($(and $(SENSE_DIR),$(wildcard $(SENSE_DIR)/m1max_sense.h),$(wildcard $(SENSE_DIR)/m1max_sense.mm)),)
  CXXFLAGS += -DHAVE_M1MAX_SENSE=1 -I$(SENSE_DIR)
  LDFLAGS += -framework IOKit
  SENSE_SRCS := $(SENSE_DIR)/m1max_sense.mm
  SENSE_DEPS := $(SENSE_DIR)/m1max_sense.mm $(SENSE_DIR)/m1max_sense.h
else
  CXXFLAGS += -DHAVE_M1MAX_SENSE=0
  SENSE_SRCS :=
  SENSE_DEPS :=
endif

TARGET := ../bin/householder_delta_wy

all: $(TARGET)

$(TARGET): householder_delta_wy.mm $(SENSE_DEPS)
	@mkdir -p ../bin
	$(CXX) $(CXXFLAGS) -o $(TARGET) householder_delta_wy.mm $(SENSE_SRCS) $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
