B2=..
B3=../e8-unrotated-baseline
BCFLAGS=-march=native -O3 -std=c11 -fPIC -fopenmp -Wall -Wextra -Werror -ffp-contract=off -I$(B2)/include -I$(B2)/cpu/e8
build/batch.so: batch.c $(B2)/cpu/e8/gemv.c $(B2)/cpu/e8/baselines.c $(B3)/decode.c
	mkdir -p build
	$(CC) $(BCFLAGS) -shared $(filter-out $(B3)/decode.c,$^) -lm -o $@.tmp
	mv $@.tmp $@

SAFLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g
build/batch_san.so: batch.c $(B2)/cpu/e8/gemv.c $(B2)/cpu/e8/baselines.c $(B3)/decode.c
	$(CC) $(BCFLAGS) $(SAFLAGS) -shared $(filter-out $(B3)/decode.c,$^) -lm -o $@
build/quant_san.so: quant.c ../e8-unrotated-baseline/base.c $(QDIR)/lattice.c $(QDIR)/kernel.c $(QDIR)/quantize.c $(QDIR)/ridge.c
	$(CC) $(BCFLAGS) $(SAFLAGS) -shared -I$(QDIR) $^ -lm -o $@
.PHONY: batch-sanitize
batch-sanitize: build/batch_san.so build/quant_san.so
	ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=8:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) $(PY) batch_check.py --san
