"""Compare project-wide file names with the inventory taken before calibration."""

import json, os
from collections import Counter
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
experiment = here.parent
project = Path(os.environ.get("DORY_PROJECT_ROOT", here))
extensions = (".safetensors", ".pt", ".bin")
before = {
    (experiment / name).resolve().relative_to(project)
    for name in (experiment / "weights.before").read_text().splitlines()
    if name.endswith(extensions)
}
output = subprocess.check_output(
    [
        "find",
        ".",
        "-type",
        "f",
        "(",
        "-name",
        "*.safetensors",
        "-o",
        "-name",
        "*.pt",
        "-o",
        "-name",
        "*.bin",
        ")",
        "-print0",
    ],
    cwd=project,
)
after = {Path(p.decode()) for p in output.split(b"\0") if p}
local = [p for p in after if (project / p).is_relative_to(experiment)]
result = dict(
    before=Counter(p.suffix for p in before),
    after=Counter(p.suffix for p in after),
    added=len(after - before),
    removed=len(before - after),
    experiment=len(local),
)
print(json.dumps(result, sort_keys=True, indent=2))
