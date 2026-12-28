"""Compare v4 and Turbo logits, then time both greedy decoders on two prompts."""

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from v4_turbo.telemetry import Sample, Sampler, energy, require

PROMPTS = {
    "reasoning": "Explain how a ring buffer distinguishes full from empty. Give a worked example with eight slots and write Python code for both operations.",
    "code": 'Apply a minimal code edit. Change the default radius from 12 to 18. Return the whole file in one Python code block, keeping all other text unchanged.\n\n```python\nfrom dataclasses import dataclass\nfrom math import hypot\n\n\n@dataclass(frozen=True)\nclass Reading:\n    station: str\n    east: float\n    north: float\n    value: float\n\n\ndef summarize(readings, center, radius=12):\n    grouped = {}\n    for reading in readings:\n        dx = reading.east - center[0]\n        dy = reading.north - center[1]\n        if hypot(dx, dy) <= radius:\n            grouped.setdefault(reading.station, []).append(reading.value)\n\n    rows = []\n    for station, values in sorted(grouped.items()):\n        rows.append({\n            "station": station,\n            "count": len(values),\n            "minimum": min(values),\n            "maximum": max(values),\n            "mean": sum(values) / len(values),\n        })\n    return rows\n```',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT)
    parser.add_argument("--samples", type=Path, help="Write raw board samples as JSON")
    args = parser.parse_args()
    import torch

    from v4_turbo.decode import run

    uuid = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    report = {
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "tests": {},
    }
    with Sampler(uuid) as sampler:
        torch.cuda.reset_peak_memory_stats()
        for label, prompt in PROMPTS.items():
            _, case = run(args.model_dir, prompt, 128, parity=True, logit_steps=128)
            report["tests"][label] = case
            for name, row in case["runs"].items():
                start, end = row["start"], row["end"]
                sampler.through(end)
                row.update(
                    energy(sampler.samples, start, end, row["tokens"], sampler.source)
                )
                row["peak_mib"] = max(
                    s.memory_mib for s in sampler.samples if start <= s.t <= end
                )
                print(
                    label,
                    name,
                    row["tokens"],
                    row["tok_s"],
                    row["blocks"],
                    row["rejected_blocks"],
                    row["measured_hz"],
                    file=sys.stderr,
                )
            gc.collect()
            torch.cuda.synchronize()
            clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if clear:
                clear()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            case["cleanup_bytes"] = torch.cuda.memory_allocated()
            require(
                case["cleanup_bytes"] == 0, f"Live CUDA bytes: {case['cleanup_bytes']}"
            )
        code = report["tests"]["code"]["runs"]["suffix-pld"]
        require(
            code["accepted"] and code["rejected_blocks"], "No partial match exercised"
        )
    report["allocator_peak_bytes"] = torch.cuda.max_memory_allocated()
    report["nvml_peak_mib"] = max(s.memory_mib for s in sampler.samples)
    report["nvml_memory_basis"] = "NVML v2 used, MiB"
    require(0 < report["nvml_peak_mib"] <= 5.8 * 1024, "Board memory out of range")
    require(all(s.memory_mib >= 0 for s in sampler.samples), "Invalid board memory")
    if args.samples:
        args.samples.write_text(
            json.dumps({"columns": Sample._fields, "samples": sampler.samples}) + "\n"
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
