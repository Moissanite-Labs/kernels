import gc
import importlib
import os
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csv
import gzip
import time

import torch

from common import check, save
from telemetry import Sample, Sampler, energy


def release():
    gc.collect()
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    n = torch.cuda.memory_allocated()
    print("post_cleanup_allocated_bytes", n)
    check(n == 0, "live CUDA allocations")
    return n


def run():
    # A single GPU must be visible. When a resource guard wraps this command
    # it sets RESOURCE_GUARD_ACTIVE=1 for the wrapped process.
    guard = os.getenv("RESOURCE_GUARD_ACTIVE")
    check(
        os.getenv("CUDA_VISIBLE_DEVICES") == "0" and (guard is None or guard == "1"),
        "guard",
    )
    uuid = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    cmd, mode = sys.argv[1:3]
    failure = None
    with Sampler(uuid) as s:
        try:
            torch.cuda.set_device(0)
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(0)
            props = torch.cuda.get_device_properties(0)
            check("RTX 3080" in props.name and props.major == 8 and props.minor == 6, props.name)
            torch.set_float32_matmul_precision("highest")
            torch.manual_seed(20261226)
            with torch.inference_mode():
                start = time.monotonic()
                importlib.import_module(cmd).run(s, mode)
        except BaseException:
            failure = traceback.format_exc()
            print(failure)
        finally:
            peak = torch.cuda.max_memory_allocated()
            n = release()
    name = f"{cmd}-{mode}"
    with gzip.open(name + ".csv.gz", "wt") as fh:
        writer = csv.writer(fh)
        writer.writerow(Sample._fields)
        writer.writerows(s.samples)
    end = s.samples[-1].t
    count = getattr(s, "tokens", 0)
    info = energy(s.samples, start, end, count or 1, s.source + "-stage")
    info["window"] = "stage including setup and teardown within guard"
    if not count:
        info.update(energy_j_per_tok=None, energy_tok_per_j=None)
    info.update(
        start=start,
        end=end,
        tokens=count,
        pytorch_peak_mib=max(peak / 2**20, getattr(s, "peak", 0)),
        nvml_peak_mib=max(r.memory_mib for r in s.samples),
        cleanup_bytes=n,
        success=failure is None,
    )
    save(name + ".nvml.json", info)
    print(info)
    if failure:
        sys.exit(1)
    check(info["nvml_peak_mib"] < (2048 if cmd == "quantize" else 5632), "board memory limit")


if __name__ == "__main__":
    run()
