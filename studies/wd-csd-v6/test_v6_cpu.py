"""Run the production kernels and host binding on CPU, including under -O."""
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import sys

if os.environ.get("TRITON_INTERPRET") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("Run via check.sh with Triton interpretation and CUDA hidden")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd_csd_v6_triton as wd


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def rejects(fn, reason):
    try:
        fn()
    except ValueError as exc:
        check(reason in str(exc), str(exc))
        return
    raise RuntimeError(f"accepted invalid input ({reason})")


def check_binding():
    k = torch.ones(1, 1, 64, 64)
    q = torch.ones(1, 2, 64)
    idx = wd.build_v6_index(k, k)
    rejects(lambda: wd.build_v6_index(k[:, :, :0], k[:, :, :0]), "positive")
    for field in ("k", "v", "ks", "vs", "vz", "bminmax", "bscale", "r_mid"):
        t = getattr(idx, field)
        for view in (t.transpose(-2, -1), t.view(torch.uint8), t.view(-1)):
            check(t.data_ptr() == view.data_ptr() and t._version == view._version, "view setup")
            rejects(lambda: wd._verify_index(replace(idx, **{field: view})), "MAC")
    # Same size and stride, different interpretation.
    rejects(lambda: wd._verify_index(replace(idx, k=idx.k.view(torch.int16))), "MAC")
    for bad in (torch.tensor([1]), torch.tensor([1, 1]), torch.tensor([[1, -1]]),
                torch.tensor([[1, 65]]), torch.tensor([[1, 2**32 + 9]]),
                torch.ones(1, 2), torch.ones(1, 2, device="meta", dtype=torch.int32), [[1, 1]]):
        rejects(lambda: wd.bind_v6_decode(q, idx, lengths=bad), "lengths")
    for dtype in (torch.int32, torch.int64):
        lengths = torch.tensor([[0, 64]], dtype=dtype)
        bound = wd.bind_v6_decode(q, idx, lengths=lengths, max_splits=2)
        lengths.fill_(-1)
        out = bound.run()
        check(bound.ws.counts.tolist() == [0, 2], "snapshot or zero-length row")
        check((out[0, 0] == 0).all() and (out[0, 1] == 1).all(), "boundary lengths")


def check_overflow():
    # Invalid arithmetic is deliberate in these interpreter fixtures only.
    with np.errstate(over="ignore", invalid="ignore"):
        for key, query, scale in ((-1., 1., 1e37), (-1e25, 1e15, None), (1., 1., 1e37)):
            q = torch.full((1, 1, 64), query)
            for n in (32, 64):
                k = torch.zeros(1, 1, n, 64)
                v = torch.ones_like(k)
                k[:, :, :32] = key
                v[:, :, 32:] = 5
                idx = wd.build_v6_index(k, v)
                for exact in (False, True):
                    out, info = wd.decode_v6(q, idx, scale=scale, exact_pivot=exact, max_splits=2)
                    check(not torch.isfinite(info["ub"][0, 0]), "overflow fixture")
                    check(info["poison"].item() == 1 and info["counts"].item() == -1
                          and torch.isnan(out).all(), "live nonfinite bound escaped")
        # Inactive overflow and a healthy sibling head must not poison the row.
        k[:, :, :32], k[:, :, 32:] = 0, -1
        q = torch.ones(1, 3, 64)
        q[:, 2] = 0
        out, info = wd.decode_v6(q, wd.build_v6_index(k, v), scale=1e37,
                                 lengths=torch.tensor([[32, 64, 64]]), max_splits=2)
        check(info["poison"].tolist() == [0, 1, 0], "mask or head isolation")
        check((out[0, 0] == 1).all() and (out[0, 2] == 3).all(), "healthy rows")


def check_late_overflow():
    # Leave the anchors finite and inject a bad bound in the second pack.
    # IDs already written for the first pack must never reach the gather.
    k = torch.zeros(1, 1, 513 * 16, 64)
    idx = wd.build_v6_index(k, torch.ones_like(k), block=16)
    bound = wd.bind_v6_decode(torch.ones(1, 1, 64), idx, max_splits=2)
    bound._launch_screen()
    check(torch.isfinite(bound.ws.part_anc).all(), "finite anchor fixture")
    bound.ws.ub[0, 512] = float("nan")
    bound._launch_compact()
    bound._launch_gather()
    bound._launch_reduce()
    check(bound.ws.poison.item() == 1 and bound.ws.counts.item() == -1
          and torch.isnan(bound.out_view).all(), "late nonfinite UB escaped")


def check_finite():
    digest = hashlib.sha256()
    k = torch.zeros(1, 1, 35, 64)
    v = torch.ones_like(k)
    v[:, :, 32:] = 3
    for mode in ("bf16", "int8_cluster", "int8_token", "int8k_int4v"):
        idx = wd.build_v6_index(k, v, mode=mode)
        for exact in (False, True):
            out, info = wd.decode_v6(torch.ones(1, 1, 64), idx, exact_pivot=exact, max_splits=2)
            check(info["counts"].item() == 2 and info["poison"].item() == 0, mode)
            check((out.double() - 41 / 35).abs().max() < 1e-6, "partial cluster mean")
            digest.update(out.numpy().tobytes())
    print("V6_CPU binding=pass overflow=pass finite=8/8 guards=pass mutation=pass workspace=pass output_sha256=" + digest.hexdigest())


def check_scale_margin_guards():
    """D6: Verify scale and margin guards in BoundV6Decode.__init__ actually fire."""
    k = torch.ones(1, 1, 64, 64)
    q = torch.ones(1, 1, 64)
    idx = wd.build_v6_index(k, k)
    for bad_scale in (0.0, -1.0, float("inf"), float("nan"), float("-inf"), 1e40):
        rejects(lambda: wd.bind_v6_decode(q, idx, scale=bad_scale), "scale")
    for bad_margin in (-1.0, float("inf"), float("nan"), float("-inf"), 1e40):
        rejects(lambda: wd.bind_v6_decode(q, idx, margin=bad_margin), "margin")
    # Valid extremes must pass.
    wd.bind_v6_decode(q, idx, scale=1e-30, margin=0.0)
    wd.bind_v6_decode(q, idx, scale=1e30, margin=1e30)


def check_index_mutation_detection():
    """D6: Verify _version/data_ptr mutation and MAC forgery are caught by run()."""
    k = torch.ones(1, 1, 64, 64)
    q = torch.ones(1, 1, 64)
    idx = wd.build_v6_index(k, k)

    # Mutate an index tensor in-place after building: _version bump must be caught.
    bound = wd.bind_v6_decode(q, idx, max_splits=2)
    idx.k.fill_(2.0)  # in-place mutation bumps _version
    rejects(lambda: bound.run(), "MAC")

    # Forge an index with a replaced tensor (different data_ptr): must be caught.
    idx2 = wd.build_v6_index(k, k)
    forged = replace(idx2, k=torch.ones_like(idx2.k))
    rejects(lambda: wd.bind_v6_decode(q, forged), "MAC")

    # Forge the MAC field directly: must be caught.
    idx3 = wd.build_v6_index(k, k)
    bad_mac = replace(idx3, _mac=b"\x00" * 32)
    rejects(lambda: wd.bind_v6_decode(q, bad_mac), "MAC")

    # Break the seal: must be caught.
    idx4 = wd.build_v6_index(k, k)
    bad_seal = replace(idx4, _seal=object())
    rejects(lambda: wd.bind_v6_decode(q, bad_seal), "unsealed")


def check_workspace_truncation():
    """D5: Verify truncated workspace tensors are rejected at bind time."""
    k = torch.ones(1, 1, 64, 64)
    q = torch.ones(1, 1, 64)
    idx = wd.build_v6_index(k, k)
    ws = wd.make_v6_workspace(q, idx, max_splits=2)

    # Truncate ids: must be rejected.
    bad_ws = replace(ws, ids=torch.empty((ws.rows, ws.c - 1), dtype=torch.int32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "ids")

    # Truncate ub: must be rejected.
    bad_ws = replace(ws, ub=torch.empty((ws.rows, ws.c - 1), dtype=torch.float32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "ub")

    # Truncate part: must be rejected.
    bad_ws = replace(ws, part=torch.empty((ws.rows, ws.max_splits, ws.d - 1), dtype=torch.float32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "part")

    # Truncate counts: must be rejected.
    bad_ws = replace(ws, counts=torch.empty((ws.rows - 1,), dtype=torch.int32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "counts")

    # Truncate part_anc: must be rejected.
    bad_ws = replace(ws, part_anc=torch.empty((ws.rows, ws.s_scr - 1), dtype=torch.float32))
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=bad_ws), "part_anc")

    # Wrong max_splits in workspace vs bind call: must be rejected.
    ws_bad_splits = wd.make_v6_workspace(q, idx, max_splits=4)
    rejects(lambda: wd.bind_v6_decode(q, idx, max_splits=2, workspace=ws_bad_splits), "workspace")

    # Valid workspace must pass.
    wd.bind_v6_decode(q, idx, max_splits=2, workspace=ws)


if __name__ == "__main__":
    check_binding()
    check_overflow()
    check_late_overflow()
    check_finite()
    check_scale_margin_guards()
    check_index_mutation_detection()
    check_workspace_truncation()
