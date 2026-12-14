PROFILE_W2 := ..
PROFILE_DIR := $(PROFILE_W2)/cpu/e8
PROFILE_CFLAGS := -std=c11 -O3 -Wall -Wextra -Werror -fopenmp -fPIC -I$(PROFILE_W2)/include -I$(PROFILE_DIR)
build/profile.so: profile.c profile_rows.c ../e8-unrotated-baseline/decode.c $(PROFILE_DIR)/gemv.c $(PROFILE_DIR)/simd.h $(PROFILE_DIR)/baselines.c
	mkdir -p build
	$(CC) $(PROFILE_CFLAGS) -c profile_rows.c -o build/profile_rows.o
	$(CC) $(PROFILE_CFLAGS) -march=native -c $(PROFILE_DIR)/baselines.c -o build/profile_base.o
	$(CC) $(PROFILE_CFLAGS) -march=native -ffp-contract=off -shared profile.c build/profile_rows.o build/profile_base.o -lm -o $@

.PHONY: profile
profile: build/profile.so build/fit.so
	CUDA_VISIBLE_DEVICES='' $(PYTHON) -I -B profile_replay.py

PROFILE_DECODE := ../e8-unrotated-baseline/decode.c
build/profile_full.so: profile_full.c $(PROFILE_DECODE) $(PROFILE_DIR)/gemv.c $(PROFILE_DIR)/simd.h $(PROFILE_DIR)/baselines.c
	mkdir -p build
	$(CC) $(PROFILE_CFLAGS) -c $(PROFILE_DIR)/gemv.c -o build/profile_gemv.o
	$(CC) $(PROFILE_CFLAGS) -march=native -c $(PROFILE_DIR)/baselines.c -o build/profile_fbase.o
	$(CC) $(PROFILE_CFLAGS) -march=native -ffp-contract=off -shared $(PROFILE_DECODE) profile_full.c build/profile_gemv.o build/profile_fbase.o -lm -Wl,--wrap=GOMP_parallel -o $@

.PHONY: profile-full
profile-full: build/profile_full.so build/fit.so
	CUDA_VISIBLE_DEVICES='' $(PYTHON) -I -B profile_full.py
