#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c LOCK.sha256
for job in streaming_all retention_all onlinecheck_all serving_24017 serving_24043 serving_24089 profileops_all sensitivity_all; do
  if test -e "raw/$job.post_mib"; then
    awk '{exit !($2==0 && $3<=5)}' "raw/$job.post_mib"
  else
    ./guard.sh "$job"
  fi
done
