#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for job in timing_all serving_24017 serving_24043 serving_24089 archive_all stress_all probes_all; do
  if test -e "raw/$job.post_mib"; then
    awk '{exit ($2!=0 || $3>5)}' "raw/$job.post_mib"
    continue
  fi
  ./guard.sh "$job"
done
