"""Offline guarded measurement. Run with run.sh."""

import os
import sys
import time
import gzip
import csv
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import torch.nn.functional as F
from models import Source, read
from textdata import tokens
from data import save, check
from telemetry import Sample, Sampler
from meter import session_metrics
from lens import extract as extract
from reference import branch as branch, projection as projection, estimate as estimate
import gc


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


SPLITS = ("eval_in", "eval_ood", "arc")


def inputs(src, report):
    prior = read(HERE / "reference.json")
    data = {
        k: tokens(src.base.root, report, part, offset, 8, 256)
        for k, part, offset in (
            ("cal_split", "train", 32768),
            ("eval_in", "test", 180224),
            ("eval_ood", "math", 0),
        )
    }
    check(
        report["sources"] == prior["sources"] and src.revision == prior["revision"],
        "split drift",
    )
    check(
        len({row.numpy().tobytes() for y in data.values() for row in y}) == 24,
        "repeated window",
    )
    data["arc"] = tokens(src.base.root, report, "arc", 0, 8, 256)
    check(
        len({row.numpy().tobytes() for y in data.values() for row in y}) == 32,
        "ARC overlap",
    )
    return data


def ids(y):
    return F.pad(y[:, :-1], (1, 0), value=1).cuda()


@torch.no_grad()
def main(out, stage):
    check(
        os.environ["HF_HUB_OFFLINE"] == "1"
        and os.environ["CUDA_VISIBLE_DEVICES"] == "0",
        "env",
    )
    uuid = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    check((props.major, props.minor) == (8, 6) and "3080" in props.name, props.name)
    torch.cuda.set_per_process_memory_fraction(6800 * 2**20 / props.total_memory)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(20261226)
    src = Source("hybrid")
    report = dict(
        revision=src.revision,
        board=props.name,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    data = inputs(src, report)
    prior = read(HERE / "prior.json")
    check(prior["sources"] == report["sources"], "hash drift")
    print(report)
    with Sampler(uuid) as sampler:
        a = time.monotonic()
        if stage == "trace":
            from traces import run

            run(src, data, report, out, sampler)
        elif stage == "cold":
            from cold import run

            run(src, data, report, out, sampler)
        elif stage == "release":
            from stage import run

            run(src, data, report, out, sampler)
        else:
            from cascade import run

            run(src, data, report, out, sampler)
        report["cleanup_bytes"] = release()
        b = time.monotonic()
        sampler.through(b)
    report.update(
        session=session_metrics(sampler.samples, a, b),
        seconds=b - a,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    with gzip.open(out / (stage + ".csv.gz"), "wt") as f:
        writer = csv.writer(f)
        writer.writerow(Sample._fields)
        writer.writerows(sampler.samples)
    save(out / (stage + ".json"), report)
    print(stage, "complete", b - a)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    sys.modules["experiment"] = sys.modules[__name__]
    main(Path(sys.argv[1]), sys.argv[2])
