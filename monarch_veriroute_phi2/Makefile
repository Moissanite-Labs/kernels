# SPDX-License-Identifier: Apache-2.0
export CUDA_VISIBLE_DEVICES :=
export HF_HUB_OFFLINE := 1
export WEIGHTS := 0
CC = gcc
BUILD ?= build
STRICT = -std=c11 -Wall -Wextra -Werror -pedantic
NATIVE = -O3 -mavx2 -mfma
SAN = -O1 -g -fno-pie -no-pie -fno-omit-frame-pointer
TESTS = rotation smoother ozaki router batch
HEADERS = $(wildcard csrc/*.h)
LIBSRC = csrc/bench_bridge.c csrc/router_bridge.c
LDLIBS = -lm -pthread

.PHONY: all test sanitize tsan exact check
all: $(BUILD)/libmv.so $(BUILD)/bench_rotation

$(BUILD):
	mkdir -p $@

$(BUILD)/libmv.so: $(LIBSRC) $(HEADERS) | $(BUILD)
	$(CC) $(STRICT) $(NATIVE) -shared -fPIC $(LIBSRC) $(LDLIBS) -o $@

$(BUILD)/bench_rotation: bench_rotation.c $(HEADERS) | $(BUILD)
	$(CC) $(STRICT) $(NATIVE) $< $(LDLIBS) -o $@

$(BUILD)/test_%: test_%.c $(HEADERS) $(LIBSRC) | $(BUILD)
	$(CC) $(STRICT) $(NATIVE) $< $(if $(filter router,$*),csrc/router_bridge.c) $(LDLIBS) -o $@

$(BUILD)/san_%: test_%.c $(HEADERS) $(LIBSRC) | $(BUILD)
	$(CC) $(STRICT) $(SAN) -fsanitize=address,undefined -fno-sanitize-recover=all $< $(if $(filter router,$*),csrc/router_bridge.c) $(LDLIBS) -o $@

$(BUILD)/tsan_router: test_router.c csrc/router_bridge.c $(HEADERS) | $(BUILD)
	$(CC) $(STRICT) $(SAN) -mavx2 -fsanitize=thread test_router.c csrc/router_bridge.c $(LDLIBS) -o $@

test: all $(addprefix $(BUILD)/test_,$(TESTS))
	set -e; for t in $(TESTS); do $(BUILD)/test_$$t; done
	python3 -I -B test_ozaki.py $(BUILD)/test_ozaki

sanitize: $(addprefix $(BUILD)/san_,$(TESTS))
	set -e; for t in $(TESTS); do ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 $(BUILD)/san_$$t; done

tsan: $(BUILD)/tsan_router
	TSAN_OPTIONS=halt_on_error=1 $(BUILD)/tsan_router

exact: | $(BUILD)
	python3 -I -B verify_exact_q.py > $(BUILD)/exact.json
	python3 -I -O -B verify_exact_q.py > $(BUILD)/optimized.json
	python3 -I -B -W error verify_exact_q.py > $(BUILD)/warnings.json
	cmp $(BUILD)/exact.json $(BUILD)/optimized.json
	cmp $(BUILD)/exact.json $(BUILD)/warnings.json
	cat $(BUILD)/exact.json

check: test sanitize tsan exact
