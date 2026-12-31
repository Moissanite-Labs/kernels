import gc
import importlib
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csv
import gzip
import time

import torch
from data import check, save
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
    check(
        os.getenv("HF_HUB_OFFLINE") == "1" and os.getenv("CUDA_VISIBLE_DEVICES") == "0",
        "guard",
    )
    uuid = subprocess.check_output(
        [os.environ["GPU_SMI"], "--id=0", "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    cmd, mode = sys.argv[1:3]
    failure = None
    with Sampler(uuid) as s:
        start = time.monotonic()
        try:
            torch.cuda.set_device(0)
            torch.cuda.init()
            torch.cuda.set_per_process_memory_fraction(
                (
                    5040
                    if (cmd == "decode" and mode == "dense") or cmd == "ssclv"
                    else 4480
                )
                * 2**20
                / torch.cuda.get_device_properties(0).total_memory
            )
            torch.cuda.reset_peak_memory_stats(0)
            props = torch.cuda.get_device_properties(0)
            check(
                props.major == 8 and props.minor == 6,
                "SM 86 required",
            )
            torch.set_float32_matmul_precision("highest")
            torch.manual_seed(20261226)
            with torch.inference_mode(cmd not in ("equilibrium", "language", "single")):
                with tempfile.TemporaryDirectory() as td:
                    if cmd in (
                        "quality",
                        "decode",
                        "native",
                        "fusion",
                        "equilibrium",
                        "language",
                        "single",
                        "ssclv",
                    ):
                        os.environ["NATIVE_LIB"] = td + "/kernels.so"
                        subprocess.run(
                            [
                                str(Path(__file__).resolve().with_name("build.sh")),
                                os.environ["NATIVE_LIB"],
                                cmd,
                            ],
                            check=True,
                        )
                    importlib.import_module(cmd).run(s, mode)
        except BaseException:
            failure = traceback.format_exc()
            print(failure)
        finally:
            peak = torch.cuda.max_memory_allocated()
            n = release()
            s.through(time.monotonic())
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
    print(info, flush=True)
    if failure:
        sys.exit(1)
    check(
        info["nvml_peak_mib"] <= (5939 if mode == "dense" else 5632),
        "board memory limit",
    )


if __name__ == "__main__":
    run()
