"""Independent FP64 verification of enclosures, selection, output, controls and append."""

import json
import sys
import math
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safe_run import run
from triton_aabb_csd_attn import Plan


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def audit(p, q, needle=None):
    t, g, d, h = p.length, p.g, p.d, p.h
    m = (t + 15) // 16
    k, v = [x.reshape(p.hk, p.cap, d)[:, :t].double() for x in (p.k, p.v)]
    scores = (q.double().reshape(p.hk, g, d) @ k.mT / math.sqrt(d)).reshape(h, t)
    s = F.pad(scores, (0, m * 16 - t), value=-torch.inf).reshape(h, m, 16)
    peak = s.amax(-1)
    slack = p.ub[:, :m].double() - peak
    lb = p.lb.double()
    logz = scores.logsumexp(-1)
    check((slack >= 0).all() and (lb <= logz).all(), "enclosure")
    j = torch.arange(m, device=q.device)
    idx = torch.where(j < p.count[:, None], p.idx[:, :m], m).long()
    keep = torch.zeros((h, m + 1), device=q.device, dtype=torch.bool).scatter_(1, idx, True)[:, :m]
    check(
        (keep.sum(1) == p.count).all() and keep[:, 0].all() and keep[:, (j + 1) * 16 > t - 128].all(),
        "indices",
    )
    dense = scores.softmax(-1)
    tok = keep.repeat_interleave(16, dim=1)[:, :t]
    rest = scores.masked_fill(~tok, -torch.inf).softmax(-1)
    mass = dense.masked_fill(tok, 0.0).sum(-1)
    ratio = mass / (1 - mass)

    def avg(x):
        return (x.reshape(p.hk, g, t) @ v).reshape(h, d)

    ref, out = avg(dense), avg(rest)
    trunc = (out - ref).norm(dim=-1)
    err = (p.out.reshape(h, d).double() - out).norm(dim=-1)
    vm = F.pad(v.norm(dim=-1), (0, m * 16 - t)).reshape(p.hk, m, 16).amax(-1).repeat_interleave(g, 0)
    vmax = vm.amax(-1)
    weighted = (
        (F.pad(dense, (0, m * 16 - t)).reshape(h, m, 16).sum(-1) * (vmax[:, None] + vm))
        .masked_fill(keep, 0.0)
        .sum(-1)
    )
    check((weighted <= p.cert.double()).all(), "device certificate")
    check((trunc <= weighted + 1e-11 * (1 + vmax)).all(), "exact output")
    check((err <= 0.0002 * (1 + vmax)).all(), "numerics")
    if p.mode != 1:
        check((ratio <= p.eps).all(), "mass budget")
    else:
        check((weighted <= 2 * p.eps * vmax).all(), "weighted budget")
    result = dict(
        heads=h,
        blocks=h * m,
        drops=int((~keep).sum()),
        dense_heads=int(keep.all(1).sum()),
        min_upper_slack=float(slack.min()),
        min_partition_slack=float((logz - lb).min()),
        max_tail_ratio=float(ratio.max()),
        max_exact_l2=float(trunc.max()),
        max_roundoff=float(err.max()),
        max_device_cert=float(p.cert.max()),
        violations=0,
    )
    if needle is not None:
        hit = (scores.argmax(1) == needle) & tok[:, needle] & (p.out.reshape(h, d)[:, 0] > 0.99)
        check(hit.all(), "needle")
        result["recalled"] = int(hit.sum())
    return result


def main():
    torch.manual_seed(93)
    rows = []
    for t in (8192, 16384, 32768):
        for h, n, d in [(14, 2, 64), (12, 2, 128), (16, 2, 128)]:
            for case in ("gaussian", "needle", "opposite"):
                q = torch.randn((1, h, 1, d), device="cuda", dtype=torch.bfloat16)
                k = torch.randn((1, n, t, d), device="cuda", dtype=q.dtype)
                v = torch.randn_like(k)
                needle = None
                if case != "gaussian":
                    needle = t // 3 + 7
                    q[..., 0] = math.sqrt(d)
                    k[..., 0] = 0
                    k[:, :, t // 2, 0] = 16.0
                    if case == "opposite":
                        k[:, :, needle // 16 * 16 : needle // 16 * 16 + 16, 0] = -6.0
                    k[:, :, needle, 0] = 32.0
                    v[..., 0] = 0
                    v[:, :, needle, 0] = 1
                for mode in ["box", "mass", "value", "quota"]:
                    p = Plan(k, v, h, mode=mode)
                    p.decode(q)
                    r = audit(p, q, needle)
                    if needle is None and mode != "quota":
                        check(r["drops"] == 0, "null")
                    rows.append(dict(case=case, mode=mode, t=t, d=d, **r))
                print(t, h, case, r["drops"])
    for mode in ["box", "mass", "value", "quota"]:
        for d in (64, 128):
            k = torch.randn((1, 2, 1041, d), device="cuda", dtype=torch.float16)
            v = torch.randn_like(k)
            q = torch.randn((1, 12, 1, d), device="cuda", dtype=k.dtype)
            k[:, :, 0, 0] = math.sqrt(d)
            q[..., 0] = 18
            p = Plan(k, v, 12, length=1023, mode=mode)
            for t in (1023, 1024, 1025, 1026):
                p.decode(q, length=t)
                rows.append(dict(case="append", mode=mode, t=t, d=d, **audit(p, q)))
    Path("controls.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run(main)
