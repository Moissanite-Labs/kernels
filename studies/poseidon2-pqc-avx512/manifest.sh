#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export LC_ALL=C
sha256sum Makefile build_and_bench.sh run_r4.sh sanitize.sh manifest.sh \
    generate_pose.py params.py pose_bounds.py poly_check.py round_check.py \
    verify_exact.py audit.py loop_counts.py time_native.py results.py \
    bench.c poseidon.c poseidon.h poly.c poly.h round.c round.h \
    bench_notes.md params_notes.md pose_notes.md poly_notes.md round_notes.md \
    STAGING.md REPORT.md README.md params.json R4.txt \
    benchmarks/{raw,metrics,ratios,assembly,loops,parity}.csv benchmarks/host.json >SHA256SUMS
sha256sum -c SHA256SUMS
