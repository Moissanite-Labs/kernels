"""Independently check saved interventions against the baseline and upstream BF16 tensors on CPU."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from experiment import (
    WIN,
    BASE,
    ARMS,
    TMP,
    RES,
    SOURCE,
    frozen,
    read,
    save,
    NORM,
    check,
    sha,
    header,
)


def audit():
    torch.set_num_threads(2)
    sel = frozen()
    rec = read(RES / "storage.json")
    check(sha(BASE) == rec["base_sha256"] and sha(WIN) == rec["winner_sha256"], "files")
    check(
        header(BASE) == header(WIN) and BASE.stat().st_size == WIN.stat().st_size,
        "storage",
    )
    values = {}
    for a in ARMS:
        path = TMP / (a + ".slots.safetensors")
        check(sha(path) == sel["slots"][a], "slots")
        values[a] = load_file(str(path))
    data = {}
    baseline = load_file(str(BASE))
    winner = load_file(str(WIN))
    keys = {k for k in baseline if k.endswith(".scales_f16")}
    check(
        len(keys) == 153 and all(set(v) == keys | {NORM} for v in values.values()),
        "keys",
    )
    with safe_open(
        str(SOURCE / "model.safetensors"), framework="pt", device="cpu"
    ) as teacher:
        for k, t in baseline.items():
            check(torch.equal(winner[k], values[sel["winner"]].get(k, t)), k)
            if k.endswith(".packed"):
                check(t.dtype == torch.uint8, k)
            elif k not in keys:
                check(
                    t.dtype == torch.bfloat16 and torch.equal(t, teacher.get_tensor(k)),
                    k,
                )
    for k in sorted(keys | {NORM}):
        a, n, s, r, b = [values[x][k] for x in ARMS]
        check(
            torch.equal(a, baseline[k])
            and all(torch.isfinite(v).all() for v in (a, n, s, r, b)),
            k,
        )
        if k == NORM:
            check(torch.equal(a, n) and torch.equal(a, s), k)
            continue
        check(a.dtype == torch.float16 and torch.equal(a, r) and torch.equal(s, b), k)
        delta = s.double() - a.double()
        check(
            torch.equal(delta, a.double() - n.double())
            and (delta.abs() <= 0.25 * a.double()).all(),
            k,
        )
        check(
            (a >= 0).all() and int((delta != 0).sum()) == sel["ridge"][k]["changed"], k
        )
        data[k] = dict(
            count=a.numel(),
            changed=int((delta != 0).sum()),
            l2_both=delta.norm().item(),
        )
    out = dict(
        total=sum(t["count"] for t in data.values()),
        reflected=sum(t["changed"] for t in data.values()),
        norm_changed={a: int((values[a][NORM] != baseline[NORM]).sum()) for a in ARMS},
        packed=sum(k.endswith(".packed") for k in baseline),
        mirror_errors=0,
        bounds_errors=0,
        projections=data,
    )
    save(RES / "interventions.json", out)
    print({k: v for k, v in out.items() if k != "projections"})


if __name__ == "__main__":
    audit()
