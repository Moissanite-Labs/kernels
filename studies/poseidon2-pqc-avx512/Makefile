CC = gcc
CFLAGS = -O3 -std=c11 -march=native -Wall -Wextra -Werror -Wpedantic
export CUDA_VISIBLE_DEVICES :=
PY = python3 -I -B
.PHONY: all clean check bench
all: libposeidon2_pqc.so poseidon2_pqc_bench

pose_generated.inc: generate_pose.py params.json
	$(PY) generate_pose.py > $@.tmp && mv $@.tmp $@

poseidon.o: poseidon.h pose_generated.inc
poly.o: poly.h
round.o: round.h
bench.o: poseidon.h poly.h round.h
%.o: %.c
	$(CC) $(CFLAGS) -fPIC -c $< -o $@
libposeidon2_pqc.so: poseidon.o poly.o round.o
	$(CC) -shared -o $@ $^
poseidon2_pqc_bench: bench.o libposeidon2_pqc.so
	$(CC) $(CFLAGS) -o $@ bench.o -L. -lposeidon2_pqc -Wl,-rpath,'$$ORIGIN'
check: all
	$(PY) verify_exact.py
bench: all
	mkdir -p benchmarks
	$(PY) time_native.py
clean:
	for file in poseidon2_pqc_bench libposeidon2_pqc.so poseidon.o bench.o round.o poly.o pose_generated.inc pose_generated.inc.tmp; do if test -f "$$file"; then unlink "$$file"; fi; done
