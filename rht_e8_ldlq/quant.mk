QDIR = ../e8-wishart-codebook/studies/e8-wishart-strataflux/c11
build/quant.so: quant.c ../e8-unrotated-baseline/base.c $(QDIR)/lattice.c $(QDIR)/kernel.c $(QDIR)/quantize.c $(QDIR)/ridge.c
	mkdir -p build
	$(CC) -O3 -Wall -Wextra -Werror -std=c11 -fPIC -shared -march=native -ffp-contract=off -fopenmp -I$(QDIR) $^ -lm -o $@
