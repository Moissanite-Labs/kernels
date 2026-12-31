# the baseline's 16-column Schur + finite 240-root sweep, unchanged.
RIDGE_W1 := ../e8-wishart-codebook/studies/e8-wishart-strataflux/c11
RIDGE_W3 := ../e8-unrotated-baseline
RIDGE_C := $(RIDGE_W3)/base.c $(RIDGE_W3)/refine.c $(addprefix $(RIDGE_W1)/,lattice.c kernel.c quantize.c ridge.c)
build/fit.so: $(RIDGE_C) $(RIDGE_W1)/e8.h
	mkdir -p build
	gcc -O3 -std=c11 -Wall -Wextra -march=native -ffp-contract=off -fopenmp -fPIC -shared -I$(RIDGE_W1) $(RIDGE_C) -lm -o $@.tmp
	mv $@.tmp $@
.PHONY: ridge-fit ridge-metrics
ridge-fit: build/fit.so
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE $(PY) ridge.py fit
ridge-metrics: build/fit.so
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PY) ridge.py measure
.PHONY: ridge-paired
ridge-paired:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PY) ridge.py paired
