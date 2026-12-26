#!/usr/bin/env sh
set -eu

DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$DIR"

TMP1=$(mktemp)
TMP2=$(mktemp)
TMP3=$(mktemp)
trap 'rm -f "$TMP1" "$TMP2" "$TMP3"' EXIT

python3 -I -B verify_summary.py > "$TMP1"
python3 -I -O -B verify_summary.py > "$TMP2"
python3 -I -B -W error verify_summary.py > "$TMP3"

diff -u "$TMP1" "$TMP2"
diff -u "$TMP1" "$TMP3"
cat "$TMP1"
