"""Compare recomputed results with the published records."""
import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "dial_compiler_suite"))
from suite_common import need


def check_csv(path, header, rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header.split())
    writer.writerows(rows)
    need(output.getvalue().encode("utf-8") == path.read_bytes(), f"{path.name} differs from replay")


def check_json(path, actual):
    need(json.loads(path.read_text(encoding="utf-8")) == actual, f"{path.name} differs from replay")
