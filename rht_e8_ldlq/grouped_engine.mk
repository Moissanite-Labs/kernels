ifndef ENG_FLAGS
include engine.mk
endif
build/grouped_engine.so: grouped_engine.c engine.c build/engine.so
	$(CC) $(ENG_FLAGS) -march=native -shared $< build/engine.so.gemv.o build/engine.so.base.o -lm -o $@
build/grouped_engine_san.so: grouped_engine.c engine.c build/engine_san.so
	$(CC) $(ENG_FLAGS) $(ENG_SAN) -march=native -shared $< build/engine_san.so.gemv.o build/engine_san.so.base.o -lm -o $@

.PHONY: grouped-engine-time grouped-engine-check grouped-engine-sanitize grouped-engine-report
grouped-engine-time: build/grouped_engine.so
	$(ENG_PY) grouped_engine.py time
grouped-engine-check: build/grouped_engine.so
	$(ENG_PY) grouped_engine.py check
grouped-engine-sanitize: build/grouped_engine_san.so
	ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=8:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) $(ENG_PY) grouped_engine.py sanitize
grouped-engine-report:
	$(ENG_PY) grouped_engine_report.py

build/wide_engine.so: grouped_engine.c engine.c build/engine.so
	$(CC) $(ENG_FLAGS) -DRHT128 -march=native -shared $< build/engine.so.gemv.o build/engine.so.base.o -lm -o $@
build/wide_engine_san.so: grouped_engine.c engine.c build/engine_san.so
	$(CC) $(ENG_FLAGS) $(ENG_SAN) -DRHT128 -march=native -shared $< build/engine_san.so.gemv.o build/engine_san.so.base.o -lm -o $@

.PHONY: wide-engine-time wide-engine-check wide-engine-sanitize
wide-engine-time: build/wide_engine.so
	$(ENG_PY) grouped_engine.py time --wide
wide-engine-check: build/wide_engine.so
	$(ENG_PY) grouped_engine.py check --wide
wide-engine-sanitize: build/wide_engine_san.so
	ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=8:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) $(ENG_PY) grouped_engine.py sanitize --wide
