# CPU-only extension. Keep global -march=native out of the dispatch unit.
E8_FLAGS := -std=c11 -O3 -Wall -Wextra -Werror -Iinclude
E8_SRC := cpu/e8/gemv.c
E8_DEPS := $(E8_SRC) cpu/e8/simd.h include/e8_gemv.h
E8_BENCH := cpu/e8/bench.c cpu/e8/baselines.c
E8_ENV := CUDA_VISIBLE_DEVICES="" OMP_PROC_BIND=true OMP_PLACES='{0},{1},{2},{3},{4},{5},{6},{7}'

$(BUILD)/libe8_gemv.so: $(E8_DEPS) | $(BUILD)
	$(CC) $(E8_FLAGS) -fopenmp -shared -fPIC $(E8_SRC) -o $@

$(BUILD)/libe8_portable.so: $(E8_DEPS) | $(BUILD)
	$(CC) $(E8_FLAGS) -DE8_PORTABLE -shared -fPIC $(E8_SRC) -o $@

$(BUILD)/e8_bench: $(E8_DEPS) $(E8_BENCH) cpu/e8/baselines.h | $(BUILD)
	$(CC) $(E8_FLAGS) -fopenmp -c $(E8_SRC) -o $(BUILD)/e8_gemv.o
	$(CC) $(E8_FLAGS) -fopenmp -march=native $(E8_BENCH) $(BUILD)/e8_gemv.o -o $@

.PHONY: bench-e8
bench-e8: $(BUILD)/e8_bench
	$(E8_ENV) $< > $(BUILD)/e8_samples.csv 2> $(BUILD)/e8_rss.txt
	python3 -I -B verify/e8_results.py $(BUILD)/e8_samples.csv > $(BUILD)/e8_results.md

E8_SAN := $(E8_FLAGS) -fopenmp -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer

.PHONY: sanitize-e8 formal-e8
sanitize-e8: | $(BUILD)
	$(CC) $(E8_SAN) -c $(E8_SRC) -o $(BUILD)/e8_san.o
	$(CC) $(E8_SAN) tests/e8_bounds.c $(BUILD)/e8_san.o -o $(BUILD)/e8_bounds
	CUDA_VISIBLE_DEVICES="" $(BUILD)/e8_bounds
	$(CC) $(E8_SAN) -march=native $(E8_BENCH) $(BUILD)/e8_san.o -o $(BUILD)/e8_bench_san
	$(E8_ENV) $(BUILD)/e8_bench_san --smoke > $(BUILD)/e8_smoke.csv

formal-e8:
	lean/check_e8.sh

.PHONY: verify-e8
verify-e8: $(BUILD)/libe8_gemv.so $(BUILD)/libe8_portable.so
	CUDA_VISIBLE_DEVICES="" CC="$(CC)" python3 -I -B verify/e8_mutants.py --build
	@set -e; export CUDA_VISIBLE_DEVICES=""; n=0; \
	for opts in "-I -B" "-I -O -B" "-I -B -W error"; do \
		n=$$((n+1)); log=$(BUILD)/e8-verify-$$n.log; \
		python3 $$opts verify/e8_oracle.py $(BUILD)/libe8_gemv.so --all > $$log; \
		python3 $$opts verify/e8_oracle.py $(BUILD)/libe8_portable.so --serial >> $$log; \
		python3 $$opts verify/e8_mutants.py >> $$log; \
		python3 $$opts verify/e8_gguf.py >> $$log; \
		python3 $$opts verify/e8_results.py receipts/e8/samples.csv --check receipts/e8/results.md >> $$log; \
		cmp $(BUILD)/e8-verify-1.log $$log; echo "$$opts passed"; \
	done
	@cat $(BUILD)/e8-verify-1.log

.PHONY: gate-e8
gate-e8:
	python3 -I -B verify/e8_results.py receipts/e8/samples.csv --check receipts/e8/results.md --gate

# Optional interoperability test. Set E8_STUDY to the Wave 1 study directory.
.PHONY: compat-e8
compat-e8: | $(BUILD)
	@test -f "$(E8_STUDY)/c11/e8.h" || { echo "Set E8_STUDY to the e8-wishart-strataflux directory"; exit 1; }
	$(CC) $(E8_FLAGS) -fopenmp -De8_init=port_init -De8_pack=port_pack -c $(E8_SRC) -o $(BUILD)/e8_compat.o
	$(CC) $(E8_FLAGS) -fopenmp -I"$(E8_STUDY)/c11" tests/e8_compat.c $(BUILD)/e8_compat.o \
		$(foreach f,lattice kernel quantize ridge,"$(E8_STUDY)/c11/$(f).c") -lm -o $(BUILD)/e8_compat
	CUDA_VISIBLE_DEVICES="" $(BUILD)/e8_compat
