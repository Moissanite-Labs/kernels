export CUDA_VISIBLE_DEVICES :=
export TMPDIR := $(CURDIR)
CXX ?= g++
CXXFLAGS = -O3 -march=native -std=c++20 -Wall -Wextra -Wno-maybe-uninitialized -Wno-uninitialized
CPU ?= 3
SOURCES = inline_policy.hpp counters.hpp driver.cpp bear.hpp wide.hpp ntt.hpp pqc.hpp

avx512_kernels: $(SOURCES)
	$(CXX) $(CXXFLAGS) driver.cpp -o $@

avx512_kernels-control: $(SOURCES)
	$(CXX) $(CXXFLAGS) -DKERNELS_CONTROL driver.cpp -o $@

bench: avx512_kernels
	taskset -c $(CPU) ./avx512_kernels --bench > raw.csv 2> bench.log

verify: avx512_kernels
	taskset -c $(CPU) python3 -I -B verify_exact.py > verify.txt
	taskset -c $(CPU) python3 -I -O -B verify_exact.py > verify-opt.txt
	taskset -c $(CPU) python3 -I -B -W error verify_exact.py > verify-werror.txt
	cmp verify.txt verify-opt.txt
	cmp verify.txt verify-werror.txt

clean:
	rm -f avx512_kernels avx512_kernels-control

.PHONY: bench verify clean
