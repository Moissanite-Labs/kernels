"""Single-process stages. All tensor artifacts live outside the source tree."""

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
from safetensors.torch import save_file, load_file
from transformers import AutoModelForCausalLM, AutoConfig
from preflight import SOURCE, sha
from corpus import TMP, RES, BOS as BOS
from lut4 import NORM, check, replace, serialize, load_packed
from factorial import calibrate

ARMS = ("A", "N_scale", "S", "R", "S+R")
KEYS = ("wiki", "long", "math", "arc")
BASE = TMP / "A.safetensors"
WIN = TMP / "model.safetensors"


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def teacher():
    return AutoModelForCausalLM.from_pretrained(
        SOURCE, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False
    ).eval()


def packed(path):
    cfg = AutoConfig.from_pretrained(
        SOURCE, local_files_only=True, trust_remote_code=False
    )
    return load_packed(cfg, path).cuda()


def header(path):
    with path.open("rb") as f:
        prefix = f.read(8)
        return prefix + f.read(int.from_bytes(prefix, "little"))


def install(model, arm):
    state = model.state_dict()
    for k, v in arm.items():
        check(k == NORM or k.endswith(".scales_f16"), k)
        check(v.dtype == state[k].dtype and v.shape == state[k].shape, k)
        state[k].copy_(v)


def fit():
    overlap = read(RES / "overlap.json")
    check(
        overlap["status"] == "verified"
        and sha(TMP / "cal.json") == overlap["cal_sha256"],
        "inputs",
    )
    labels = torch.tensor(read(TMP / "cal.json"), device="cuda")
    check(labels.shape == (64, 256), "calibration")
    m = replace(teacher().cuda(), True)
    torch.cuda.empty_cache()
    serialize(m, BASE)
    print("Baseline saved", BASE.stat().st_size)
    t = teacher()
    check(
        torch.equal(m.model.embedding_norm.weight.cpu(), t.model.embedding_norm.weight),
        "norm",
    )
    check(torch.equal(m.lm_head.weight.cpu(), t.lm_head.weight), "head")
    arms, sel = calibrate(t, m, labels)
    check(len(sel["ridge"]) == 153, "coverage")
    for k, a in arms["A"].items():
        n, s, r, both = (arms[x][k] for x in ARMS[1:])
        if k == NORM:
            check(torch.equal(a, n) and torch.equal(a, s), k)
        else:
            check(torch.equal(n.float() - a.float(), a.float() - s.float()), k)
            check(torch.equal(a, r) and torch.equal(s, both), k)
    for name, values in arms.items():
        save_file(
            {k: v.contiguous() for k, v in values.items()},
            str(TMP / (name + ".slots.safetensors")),
        )
    install(m, arms[sel["winner"]])
    serialize(m, WIN)
    sel.update(
        data_sha256=overlap["data_sha256"],
        cal_sha256=overlap["cal_sha256"],
        slots={a: sha(TMP / (a + ".slots.safetensors")) for a in ARMS},
    )
    save(RES / "selection.json", sel)
    print("Frozen", sel["winner"], sel["SR"]["validation"])
    a, b = load_file(str(BASE)), load_file(str(WIN))
    changed = []
    for k in a:
        if a[k].is_floating_point():
            for v in (a[k], b[k]):
                for chunk in v.flatten().split(2**22):
                    check(torch.isfinite(chunk).all(), k)
        if not torch.equal(a[k], b[k]):
            check(k == NORM or k.endswith(".scales_f16"), k)
            changed.append(k)
    store = dict(
        bytes=WIN.stat().st_size,
        delta_bytes=WIN.stat().st_size - BASE.stat().st_size,
        same_header=header(BASE) == header(WIN),
        header_sha256=hashlib.sha256(header(WIN)).hexdigest(),
        base_sha256=sha(BASE),
        winner_sha256=sha(WIN),
        tensors=len(a),
        changed=changed,
        nonfinite=0,
        extra_flops=0,
    )
    save(RES / "storage.json", store)
    return dict(winner=sel["winner"], selection_sha256=sha(RES / "selection.json"))


def frozen():
    sel = read(RES / "selection.json")
    check(
        sha(RES / "selection.json")
        == read(RES / "fit.json")["result"]["selection_sha256"],
        "selection",
    )
    return sel


@torch.no_grad()
def run(stage):
    if stage == "fit":
        return fit()
    sel = frozen()
    if stage.startswith("decode"):
        from decode import trial

        _, pair, arm = stage.split("_")
        check(arm in ("A", sel["winner"]), arm)
        return trial(arm, int(pair))
    from score import evaluate

    check(sha(TMP / "data.json") == sel["data_sha256"], "test freeze")
    return evaluate(stage, sel, read(TMP / "data.json"))


if __name__ == "__main__":
    check(os.environ.get("HF_HUB_OFFLINE") == "1", "offline")
    sys.modules["experiment"] = sys.modules[__name__]
    torch.manual_seed(18)
    stage = sys.argv[1]
    start = time.monotonic()
    print(stage, torch.cuda.get_device_name())
    result = run(stage)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    meta = dict(
        stage=stage,
        device=torch.cuda.get_device_name(),
        seconds=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        cleanup_bytes=torch.cuda.memory_allocated(),
    )
    print(meta)
    check(meta["cleanup_bytes"] == 0, "live allocations")
    save(RES / (stage + ".json"), dict(**meta, result=result))
