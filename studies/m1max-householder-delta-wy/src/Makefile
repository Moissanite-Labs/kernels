CXX := clang++
SENSE_DIR := ../../../04_sensors_physical_world/m1max_sense_helper
CXXFLAGS := -std=c++17 -O2 -mcpu=apple-m1 -fobjc-arc -Wall -Wextra -Werror -I$(SENSE_DIR)
LDFLAGS := -framework Metal -framework Foundation -framework Accelerate -framework IOKit

TARGET := ../bin/householder_delta_wy

all: $(TARGET)

$(TARGET): householder_delta_wy.mm $(SENSE_DIR)/m1max_sense.mm $(SENSE_DIR)/m1max_sense.h
	$(CXX) $(CXXFLAGS) -o $(TARGET) householder_delta_wy.mm $(SENSE_DIR)/m1max_sense.mm $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
