"""Evaluate the four eligible arms once on the reserved eight windows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from common import (
    RES,
    NORM,
    calibration,
    check,
    fingerprint,
    install,
    path,
    read,
    ref,
    run,
    save,
    sha,
    slots,
    store,
    student,
    val,
)
from sequential import previous, rank, LAM, GAMMA

ELIGIBLE = ("M2", "GS1", "GS2", "GS_block")
FITTED = ("S1", "M2", "GS1", "GS2", "GS2_damp", "GS_block", "BEST")
ARMS = ("A", "v1") + FITTED + tuple("N_" + k for k in FITTED)


def reflect(a, d):
    check(d.keys() == a.keys() and torch.equal(a[NORM], d[NORM]), "norm")
    out = {NORM: a[NORM]}
    for k, v in d.items():
        if k == NORM:
            continue
        check(k.endswith(".scales_f16") and v.dtype == torch.float16, k)
        n = (2 * a[k].double() - v.double()).half()
        check(torch.equal(n.double() - a[k], a[k].double() - v), "inexact reflection")
        out[k] = n
    return out


def drift(a, d):
    rows = []
    for i in range(24):
        keys = [k for k in a if k.startswith(f"model.layers.{i}.")]
        v = torch.cat([a[k].flatten() for k in keys]).double()
        z = torch.cat([d[k].flatten() for k in keys]).double()
        delta = z - v
        rel = delta / v.clamp_min(1e-30)
        check(torch.isfinite(z).all() and (delta.abs() <= v / 4).all(), "scale range")
        rows.append(
            dict(
                layer=i,
                projections=len(keys),
                scales=len(v),
                changed=int((z != v).sum()),
                mean_relative=float(rel.mean()),
                mean_abs_relative=float(rel.abs().mean()),
                rms_relative=float(rel.square().mean().sqrt()),
                max_abs_relative=float(rel.abs().max()),
                l2_delta=float(delta.norm()),
            )
        )
    check(sum(r["scales"] for r in rows) == 22910464, "scales")
    return rows


def recipes():
    fixed = previous("scalar")
    cv = previous("adaptive")
    second = previous("second")
    scalar = rank(fixed)
    first = rank(fixed | {"layer_cv": cv["layer_cv"]})
    check(len(fixed) == 6 and first == cv["GS1"]["selected"], "GS1 rank")
    check(cv["layer_cv"]["gamma"] == fixed[scalar]["gamma"], "adaptive damping")
    for i, lam in enumerate(LAM):
        for j, gamma in enumerate(GAMMA):
            c = fixed[f"s{i}{j}"]
            check(c["gamma"] == gamma and c["penalties"] == [lam] * 24, "grid")
    for row in cv["layer_cv"]["trace"]:
        check(
            row["penalty"] == LAM[row["cv_delta"].index(min(row["cv_delta"]))],
            "fold minimum",
        )
    damp = rank({k: second[k] for k in ("d0", "d1")})
    check(second["GS2_damp"]["selected"] == damp, "damping")
    check(
        second["GS2"]["gamma"] == 1 and second["GS_block"]["mode"] == "block", "sweep"
    )
    chosen = {"GS1": cv["GS1"]} | {
        k: second[k] for k in ("GS2", "GS2_damp", "GS_block")
    }
    for r in chosen.values():
        check(r["penalties"] == cv["GS1"]["penalties"], "schedule")
    return {k: {f: v for f, v in r.items() if f != "trace"} for k, r in chosen.items()}


def select():
    config = recipes()
    pins = previous("start")["pins"]
    config["M2"] = dict(
        source="S1",
        mode="jacobi",
        gamma=1.0,
        grid_indices=read(RES.parent / "m2_grid.json"),
        sha256=pins["M2"],
        kl=previous("start")["hyper"]["M2"],
    )
    for name, row in config.items():
        fingerprint(path(name), row["sha256"])
    _, ids = calibration()
    h, m = ref(), student()
    losses = {}
    for name in ELIGIBLE:
        install(m, slots(name))
        losses[name] = val(m, ids, h, 56)
        print(name, losses[name])
    best = min(losses, key=losses.get)
    print("BEST", best)
    store("BEST", slots(best))
    base = slots("A")
    for name in FITTED:
        null = reflect(base, slots(name))
        if name == "S1":
            check(
                all(torch.equal(v, null[k]) for k, v in slots("N_S1").items()),
                "S1 null",
            )
        else:
            store("N_" + name, null)
    save(RES / "drift.json", {k: drift(base, slots(k)) for k in ARMS})
    return dict(
        candidates=losses,
        best=best,
        hyper=config,
        chosen=config[best],
        data_sha256=read(RES / "overlap.json")["data_sha256"],
        arms={k: dict(sha256=sha(path(k)), delta_bytes=0, extra_flops=0) for k in ARMS},
    )


if __name__ == "__main__":
    check(not (RES / "freeze.sha256").exists(), "selection already frozen")
    run("selection", select)
