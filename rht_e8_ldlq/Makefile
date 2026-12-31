export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_WAIT_POLICY := PASSIVE
export PYTHONDONTWRITEBYTECODE := 1
PYTHON ?= python3
PY := $(PYTHON) -I -B
.DEFAULT_GOAL := all
.NOTPARALLEL:
include ridge.mk
include quant.mk
include batch.mk
include engine.mk
include grouped_engine.mk
include profile.mk

.PHONY: all prepare fit metrics score-fp score-native correctness timing loaded reports verify checksums
all: prepare fit metrics score-fp score-native correctness timing loaded reports verify checksums

prepare: build/fit.so build/quant.so build/batch.so build/engine.so
	mkdir -p results
	$(PY) prepare.py
	OPENBLAS_NUM_THREADS=5 $(PY) model.py results/capture.json capture
	$(PY) orthogonal.py
fit: ridge-fit
	OMP_NUM_THREADS=2 $(PY) rht.py
	$(PY) groups.py
	OMP_NUM_THREADS=2 $(PY) extra.py fit
	$(PY) matched.py fit
metrics: ridge-metrics
	$(PY) measure.py
	$(PY) grouped_metrics.py
	$(PY) extra.py measure
	$(PY) matched.py measure
	$(PY) mechanism.py
score-fp:
	OPENBLAS_NUM_THREADS=4 $(PY) score.py --ridge --rotation --grouped
	$(MAKE) ridge-paired
score-native:
	OMP_NUM_THREADS=4 $(PY) score.py --native --ridge --rotation --grouped e15w
correctness: engine-check engine-sanitize engine-mutants engine-fixed engine-stall batch-sanitize grouped-engine-check grouped-engine-sanitize wide-engine-check wide-engine-sanitize
timing: engine-time
# Replay concurrently with the two scoring workloads to exercise stragglers.
loaded:
	bash loaded.sh
reports: engine-report grouped-engine-report
	$(PY) report.py
verify:
	bash check.sh
checksums:
	git ls-files -z -- ':!SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
	sha256sum -c SHA256SUMS
