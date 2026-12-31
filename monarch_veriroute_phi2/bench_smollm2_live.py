#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline FP32 SmolLM2 replay. Run make check first. No framework or device dispatch."""

import os

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", WEIGHTS="0",
                  OPENBLAS_NUM_THREADS="3", OMP_NUM_THREADS="1",
                  TOKENIZERS_PARALLELISM="false")
import argparse
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
WIKI = "b08601e04326c79dfdd32d625aee71d232d685c3"
HASHES = {"validation": "3ad26b10d6cbc5fd34818a16a10a3be0c6c076e013fb9fc5e7378ead0d06f8ac",
          "test": "1d570a1d9282cf0dcdd8729222353ccca7db3cd50389da054d6b780f0870fc97"}
ARMS = ("monarch", "shift", "disjoint", "padded")
FILTERS = {"phi2": (0, 0), "frame4": (0, 4), "frame8": (0, 8),
           "med3": (1, 0), "ema": (2, 0)}
BLOCK = 16
LAYERS = 30


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rss():
    kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    check(10*kib < 13*1024**2, "RSS budget exceeded")
    return kib


def verified(path, digest):
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == digest,
              f"unexpected {path.name}")
    return path


def prompts(model, wiki):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(verified(model / "tokenizer.json", TOKENIZER)))
    windows = []
    for split, sha in HASHES.items():
        table = pq.read_table(wiki / f"{split}-00000-of-00001.parquet",
                              columns=["text"], use_threads=False)
        text = "\n\n".join(table["text"].to_pylist())
        ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype="<u4")
        starts = np.arange(32)*len(ids)//32
        rows = ids[starts[:, None] + np.arange(128)]
        check(hashlib.sha256(rows).hexdigest() == sha, f"{split} token digest")
        windows.append(rows)
    return *windows, ids[:3200].copy()[None]


def weights(model):
    # BF16 interchange representation -> FP32 one tensor at a time.
    cfg = json.loads((model / "config.json").read_text())
    expected = dict(num_hidden_layers=LAYERS, hidden_size=576, num_attention_heads=9,
                    num_key_value_heads=3, rope_theta=100000, rope_interleaved=False,
                    rms_norm_eps=1e-5, tie_word_embeddings=True)
    check(all(cfg.get(k) == v for k, v in expected.items()), "model architecture")
    w = {}
    with verified(model / "model.safetensors", MODEL).open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        start = f.tell()
        for name, info in header.items():
            if name == "__metadata__":
                continue
            check(info["dtype"] == "BF16", "weight type")
            a, b = info["data_offsets"]
            f.seek(start + a)
            u = np.fromfile(f, "<u2", (b-a)//2).astype(np.uint32)
            u <<= 16
            w[name.removeprefix("model.").removesuffix(".weight")] = (
                u.view(np.float32).reshape(info["shape"]))
    return w


def library():
    lib = ct.CDLL(str(ROOT / "build/libmv.so"))
    u, p, f = ct.c_uint32, ct.c_void_p, ct.c_double
    lib.mv_batch.argtypes = [p, p, u, u, u, u, u, p, p]
    lib.mv_restore.argtypes = [p, p, u]
    lib.mv_filter_blocks.argtypes = [p, p, u, u, u, u, u]
    lib.mv_logits.argtypes = [p, p, p, u, u, u]
    lib.mv_logits.restype = None
    lib.mv_route.argtypes = [u, u, u, u, p, p, p, p, p, p, u, p, p]
    lib.mv_angles.argtypes = [f, ct.c_int, p, p]
    lib.mv_angles.restype = None
    return lib


def codec(lib, x, arm, bits, predict=0, store=False):
    x = np.ascontiguousarray(x, np.float32)
    d = x.shape[-1]
    rows = x.size//d
    check(d in (192, 576) and (bits or arm == "monarch"), "codec shape")
    y = np.empty_like(x)
    crest = ct.c_double()
    payload = None
    if store:
        check((d, bits, arm) == (192, 4, "monarch"), "storage layout")
        payload = np.empty((rows, 112), np.uint8)
    check(lib.mv_batch(x.ctypes.data, y.ctypes.data, rows, d, ARMS.index(arm),
                       bits, predict, ct.byref(crest),
                       payload.ctypes.data if store else None) == 0, "codec")
    return y, crest.value, payload


def smooth(lib, x, mode):
    if mode not in FILTERS:
        return x
    x = np.ascontiguousarray(x, np.float32)
    y = np.empty_like(x)
    d = x.shape[-1]
    check(x.shape[-2] % BLOCK == 0, "temporal boundary")
    check(lib.mv_filter_blocks(x.ctypes.data, y.ctypes.data, x.size//d, d,
                               BLOCK, *FILTERS[mode]) == 0, "smoother")
    return y


def angles(length):
    freq = 100000.0 ** (-np.arange(32, dtype=np.float32)/32)
    angle = np.arange(length, dtype=np.float32)[:, None, None]*freq
    return np.cos(angle), np.sin(angle)


def rope(x, phase):
    c, s = phase
    v = x.reshape(*x.shape[:-1], -1, 64)
    a, b = v[..., :32], v[..., 32:]
    return np.concatenate((a*c-b*s, a*s+b*c), axis=-1).reshape(x.shape)


def transform(lib, setting, phase, bias, q, k, v):
    name, bits = setting
    if name in ARMS:
        qr, cq, _ = codec(lib, q, name, bits)
        kr, ck, _ = codec(lib, k-bias, name, bits)
        vr, cv, _ = codec(lib, v, name, bits)
        return rope(qr, phase), rope(kr+bias, phase), vr, (cq, ck, cv)
    # The reference bias is fitted on validation data only. Rotate it
    # separately so temporal filters act on centered post-RoPE residuals.
    residual = rope(k-bias, phase)
    pred = BLOCK if name == "dpcm" else 0
    kr, _, _ = codec(lib, smooth(lib, residual, name), "monarch", bits, pred)
    vr, _, _ = codec(lib, smooth(lib, v, name), "monarch", bits, pred)
    return rope(q, phase), kr+rope(np.broadcast_to(bias, k.shape), phase), vr, None


def normalize(x, w):
    return (x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+1e-5))*w


def attention(q, k, v):
    # Three query heads per KV head. Tile queries to bound the long-context RSS.
    b, n, _ = q.shape
    q = q.reshape(b, n, 3, 3, 64).transpose(0, 2, 3, 1, 4)
    k = k.reshape(b, n, 3, 64).transpose(0, 2, 3, 1)[:, :, None]
    v = v.reshape(b, n, 3, 64).transpose(0, 2, 1, 3)[:, :, None]
    out = np.empty(q.shape, np.float32)
    for i in range(0, n, 128):
        end = min(i+128, n)
        z = (q[..., i:end, :] @ k[..., :end])*0.125
        mask = np.arange(end) > np.arange(i, end)[:, None]
        z[..., mask] = -np.inf
        z -= z.max(axis=-1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(axis=-1, keepdims=True)
        out[..., i:end, :] = z @ v[..., :end, :]
    return out.transpose(0, 3, 1, 2, 4).reshape(b, n, 576)


def forward(w, ids, lib, setting=None, bias=None, observe=None, score=True):
    phase = angles(ids.shape[1])
    h = w["embed_tokens"][ids]
    for layer in range(LAYERS):
        prefix = f"layers.{layer}."
        x = normalize(h, w[prefix+"input_layernorm"])
        q, k, v = (x @ w[prefix+f"self_attn.{p}_proj"].T for p in "qkv")
        if observe:
            observe(layer, phase, h, q, k, v)
        if setting:
            q, k, v, _ = transform(lib, setting, phase, bias[layer], q, k, v)
        else:
            q, k = rope(q, phase), rope(k, phase)
        h += attention(q, k, v) @ w[prefix+"self_attn.o_proj"].T
        u = normalize(h, w[prefix+"post_attention_layernorm"])
        gate = u @ w[prefix+"mlp.gate_proj"].T
        gate /= 1 + np.exp(-gate)
        gate *= u @ w[prefix+"mlp.up_proj"].T
        h += gate @ w[prefix+"mlp.down_proj"].T
        rss()
    if score:
        last = normalize(h[:, :-1], w["norm"]).reshape(-1, 576)
        labels = ids[:, 1:].flatten()
        loss = 0.0
        for i in range(0, len(labels), 64):
            logits = last[i:i+64] @ w["embed_tokens"].T
            logits -= logits.max(axis=-1, keepdims=True)
            correct = logits[np.arange(len(logits)), labels[i:i+len(logits)]]
            loss += (np.log(np.exp(logits).sum(axis=1, dtype=np.float64))-correct).sum()
        return math.exp(loss/len(labels))


def settings():
    return ([(a, b) for b in (2, 4, 8) for a in ARMS] +
            [(m, b) for b in (2, 3) for m in ("centered", "dpcm", *FILTERS)])


def perplexities(lib, w, valid, test):
    bias = []

    def fit(layer, phase, h, q, k, v):
        bias.append(k.mean(axis=(0, 1), dtype=np.float64).astype(np.float32))

    forward(w, valid, lib, observe=fit, score=False)
    ref = forward(w, test, lib)
    check(abs(ref-37.89682) < 0.01, "reference PPL mismatch")
    print("reference", ref, rss(), file=sys.stderr, flush=True)
    ppls = {}
    for setting in settings():
        ppl = forward(w, test, lib, setting, bias)
        print(*setting, ppl, rss(), file=sys.stderr, flush=True)
        ppls[setting] = ppl
    return ref, bias, ppls


def exact(lib, q, k):
    q, k = (np.ascontiguousarray(a, np.float64) for a in (q, k))
    check(q.ndim == k.ndim == 2 and q.shape[1] == k.shape[1], "logit shapes")
    out = np.empty((len(q), len(k)), np.float64)
    lib.mv_logits(q.ctypes.data, k.ctypes.data, out.ctypes.data,
                  len(q), len(k), q.shape[1])
    return out


def logsoftmax(z):
    z = z-z.max(axis=-1, keepdims=True)
    return z-np.log(np.exp(z).sum(axis=-1, keepdims=True))


def kl(lp, lq):
    return float((np.exp(lp)*(lp-lq)).sum(axis=-1).mean())


def top16(score):
    return np.argsort(-score, axis=-1, kind="stable")[..., :16]


def recall(truth, found):
    return float((truth[..., :, None] == found[..., None, :]).any(axis=-1).mean())


def get_rows(a, i):
    return np.take_along_axis(a, i, axis=-1)


def head_logits(lib, q, k, use_exact):
    # Query at the last position in each independent prompt, all nine heads.
    q = q[:, -1].reshape(-1, 3, 3, 64)
    k = k.reshape(len(k), -1, 3, 64).transpose(0, 2, 1, 3)
    if use_exact:
        return np.array([[exact(lib, q[i, h], k[i, h]) for h in range(3)]
                         for i in range(len(q))])
    return (q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2))/8


def observe_clean(lib, w, test, bias, ppls):
    # Fix unperturbed inputs for local errors. Only PPL propagates codec
    # errors into the next layer. Sample four evenly spaced test windows.
    from collections import Counter
    acc = {s: Counter() for s in settings()}

    def measure(layer, phase, h, q, k, v):
        query, key = rope(q, phase), rope(k, phase)
        ref = logsoftmax(head_logits(lib, query, key, True))
        truth = top16(ref)
        for (name, bits), stat in acc.items():
            qr, kr, vr, crest = transform(lib, (name, bits), phase, bias[layer], q, k, v)
            pred = logsoftmax(head_logits(lib, qr, kr, False))
            stat["kl"] += kl(ref, pred)
            stat["recall16"] += recall(truth, top16(pred))
            if name in ARMS:
                hr, ch, _ = codec(lib, h, name, bits)
                for field, val in zip(("q", "k", "v", "hidden"), (*crest, ch)):
                    stat[field+"_crest"] += val
                stat["k_only_kl"] += kl(ref, logsoftmax(head_logits(lib, query, kr, False)))
                stat["q_only_kl"] += kl(ref, logsoftmax(head_logits(lib, qr, key, False)))
                for field, x, y in (("q", query, qr), ("k", key, kr),
                                    ("v", v, vr), ("hidden", h, hr)):
                    signal = k-bias[layer] if field == "k" else x
                    stat[field+"_power"] += np.mean(np.square(signal, dtype=np.float64))
                    stat[field+"_mse"] += np.mean(np.square(x-y, dtype=np.float64))
            else:
                for field, err in (("k", kr-key), ("v", vr-v)):
                    stat[field+"_mae"] += np.abs(err).mean(dtype=np.float64)
                    stat[field+"_mse"] += np.mean(np.square(err, dtype=np.float64))
                    # Signal after an explicit low-pass projection onto block means.
                    low = err.reshape(-1, BLOCK, err.shape[-1]).mean(axis=1, dtype=np.float64)
                    stat[field+"_low_mae"] += np.abs(low).mean()
                    stat[field+"_low_mse"] += (low*low).mean()

    forward(w, test[::8], lib, observe=measure, score=False)
    rot, temporal = {}, {}
    for (arm, bits), stat in acc.items():
        row = {k: float(v)/LAYERS for k, v in stat.items()}
        row["ppl"] = ppls[arm, bits]
        if arm in ARMS:
            for field in ("q", "k", "v", "hidden"):
                row[field+"_sqnr_db"] = 10*math.log10(row.pop(field+"_power") /
                                                      row.pop(field+"_mse"))
            rot.setdefault(str(bits), {})[arm] = row
        else:
            for field in ("k", "v", "k_low", "v_low"):
                row[field+"_rmse"] = math.sqrt(row.pop(field+"_mse"))
            temporal.setdefault(str(bits), {})[arm] = row
    return rot, temporal


def routed(lib, w, ids, bias):
    capacity, total, layer = 2048, 3072, 15
    cache = {}

    def collect(i, phase, h, q, k, v):
        if i == layer:
            cache.update(k=rope(k, phase)[0, :total], pre=k[0, :total].copy(),
                         v=v[0, :total].copy(), q=rope(q, phase)[0, total:])

    forward(w, ids, lib, observe=collect, score=False)
    keys, queries = cache["k"], cache["q"].reshape(-1, 9, 64)
    # Cycle through the nine actual query heads. Embed each in its own
    # KV group so the 192D dot is precisely the corresponding GQA logit.
    nq = len(queries)
    q = np.zeros((nq, 3, 64), np.float32)
    row = np.arange(nq)
    group = (row % 9)//3
    q[row, group] = queries[row, row % 9]
    q = q.reshape(nq, 192)
    full = exact(lib, q, keys)

    # Asymmetric inner-product to squared-L2 lift. Freeze the bound and
    # quantization range at the initial fill. Fail if later keys exceed them.
    y = codec(lib, keys, "monarch", 0)[0]
    norm2 = np.square(y, dtype=np.float64).sum(axis=1)
    radius = 1.25*math.sqrt(norm2[:capacity].max())
    check(max(norm2) <= radius**2, "index radius exceeded")
    extra = np.sqrt((radius**2-norm2)/32)
    # Visit the lift first so the last prefix test includes its contribution.
    lifted = np.column_stack((np.repeat(extra[:, None], 32, axis=1), y))
    scale = 1.25*np.abs(lifted[:capacity]).max()/127
    check(np.abs(lifted).max() <= 127*scale, "index scale exceeded")
    query = codec(lib, q, "monarch", 0)[0]
    norm = np.linalg.norm(query, axis=1, keepdims=True)
    check(np.all(np.isfinite(norm) & (norm > 0)), "invalid query norm")
    query = query / norm*radius
    query = np.pad(query, ((0, 0), (32, 0)))

    def sq8(a):
        return np.ascontiguousarray(np.clip(np.rint(a/scale), -127, 127)+128, np.uint8)

    codes, probes = sq8(lifted), sq8(query)
    kr, _, pk = codec(lib, cache["pre"]-bias[layer], "monarch", 4, store=True)
    vr, _, pv = codec(lib, cache["v"], "monarch", 4, store=True)
    payload = np.column_stack((pk, pv))
    storage = np.empty((capacity, 224), np.uint8)
    found = np.empty((nq, 64), np.uint32)
    d2 = np.empty_like(found, np.int32)
    ns, stats = np.empty(nq, np.uint64), np.empty(4, np.uint64)
    ptrs = (a.ctypes.data for a in (codes, probes, found, d2, ns, stats))
    check(lib.mv_route(capacity, 224, nq, 64, *ptrs, 224, payload.ctypes.data,
                       storage.ctypes.data) == 0, "dynamic graph")
    # TSan runs in its own process. No trace or activations are written to disk.
    trace = b"".join(a.tobytes() for a in (codes, payload, probes, found))
    subprocess.run([ROOT / "build/tsan_router", "--stream"], input=trace,
                   stdout=sys.stderr, check=True, env=dict(os.environ, TSAN_OPTIONS="halt_on_error=1"))
    first = capacity//2
    live = np.arange(first, total)
    check(tuple(stats[:2]) == (first, first) and found.min() >= first and
          found.max() < total and np.all(np.diff(np.sort(found, axis=1)) != 0),
          "slot reuse")
    check(np.array_equal(storage[live % capacity], payload[live]), "stale payload")
    delta = codes[found].astype(np.int32) - probes[:, None].astype(np.int32)
    check(np.array_equal((delta*delta).sum(axis=-1), d2), "SQ8 distance mismatch")

    def restore(start):
        data = np.ascontiguousarray(storage[live % capacity, start:start+112])
        out = np.empty((capacity, 192), np.float32)
        check(lib.mv_restore(data.ctypes.data, out.ctypes.data, capacity) == 0,
              "restore")
        return out

    rk, rv = restore(0), restore(112)
    check(np.array_equal(rk, kr[first:]) and np.array_equal(rv, vr[first:]),
          "KV round trip")
    phase = tuple(a[first:] for a in angles(total))
    decoded = rope(rk+bias[layer], phase)
    candidates = decoded[found-first].astype(np.float64)
    est = (q[:, None].astype(np.float64)*candidates).sum(axis=-1)/8
    pick = top16(est)
    chosen, scores = get_rows(found, pick), get_rows(est, pick)
    lp, approx = logsoftmax(full), logsoftmax(scores)
    selected = get_rows(lp, chosen)
    target = top16(full)
    matched = (target[..., :, None] == chosen[..., None, :]).any(axis=-1)
    top_mass = np.exp(get_rows(lp, target))
    approx_v = rv.reshape(capacity, 3, 64)[chosen-first, group[:, None]]
    ref_v = cache["v"].reshape(total, 3, 64)[:, group].transpose(1, 0, 2)
    err = (np.exp(approx)[:, None] @ approx_v - np.exp(lp)[:, None] @ ref_v)
    return dict(layer_zero_based=layer, keys=total, capacity=capacity, queries=nq,
                evicted=int(stats[0]), reused=int(stats[1]), visited=int(stats[2]),
                early_exits=int(stats[3]), stale_ids=0, rebuilds=0, tsan_readers=8,
                payload_bytes_per_slot=224, index_code_bytes_per_slot=224,
                query_saturations=int((np.abs(np.rint(query/scale)) > 127).sum()),
                search_p99_us=float(np.percentile(ns, 99, method="higher"))/1000,
                sq8_recall16=recall(target, found[:, :16]),
                recall16=recall(target, chosen),
                active_recall16=recall(top16(full[:, first:])+first, chosen),
                mass16=float(np.exp(selected).sum(axis=1).mean()),
                weighted_recall16=float(((top_mass*matched).sum(axis=1) /
                                         top_mass.sum(axis=1)).mean()),
                optimal_mass16=float(top_mass.sum(axis=1).mean()),
                active_mass=float(np.exp(lp[:, first:]).sum(axis=1).mean()),
                value_rmse=float(np.sqrt(np.mean(err*err))),
                conditional_kl=kl(logsoftmax(selected), approx),
                routed_to_full_kl=kl(approx, selected), full_to_routed_kl="+Infinity")


def horizon(lib):
    def error(x, reduced):
        c, s = ct.c_double(), ct.c_double()
        lib.mv_angles(x, reduced, ct.byref(c), ct.byref(s))
        return abs(math.remainder(math.atan2(s.value, c.value)-x, math.tau))

    def first(tolerance):
        lo, hi = 0.0, math.pi
        for _ in range(64):
            mid = (lo+hi)/2
            if error(mid, False) < tolerance:
                lo = mid
            else:
                hi = mid
        return hi

    grid = [i*math.pi/32 for i in range(-32768, 32769)]
    return dict(raw_half_rad=error(0.5, False), raw_pi=error(math.pi, False),
                first_raw_milliradian=first(0.001),
                first_raw_centiradian=first(0.01),
                first_reduction_boundary=math.pi/2,
                boundary_error=error(math.pi/2, True),
                raw_max=max(error(x, False) for x in grid),
                reduced_max=max(error(x, True) for x in grid))


def report(lib, w, test, context, baseline, bias, ppls, rotation_bench):
    rot, temporal = observe_clean(lib, w, test, bias, ppls)
    print("local errors measured", rss(), file=sys.stderr, flush=True)
    router = routed(lib, w, context, bias)
    return dict(model="HuggingFaceTB/SmolLM2-135M", model_sha256=MODEL,
                split_sha256=HASHES, stream_sha256=hashlib.sha256(context).hexdigest(),
                layers=LAYERS, prompts=len(test),
                labels=int(test[:, 1:].size), diagnostic_queries=4*9*LAYERS,
                calibration_tokens=4096, reference_ppl=baseline,
                microbench=rotation_bench, rotation=rot, temporal=temporal,
                routing=router, pade=horizon(lib), peak_rss_kib=rss())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local snapshot directory")
    parser.add_argument("--wiki", type=Path, default=Path.home()/".cache/huggingface/hub"/
                        "datasets--Salesforce--wikitext/snapshots"/WIKI/"wikitext-2-raw-v1")
    args = parser.parse_args()
    rotation_bench = json.loads(subprocess.check_output([ROOT / "build/bench_rotation"]))
    valid, test, context = prompts(args.model, args.wiki)
    lib, w = library(), weights(args.model)
    baseline, bias, ppls = perplexities(lib, w, valid, test)
    result = report(lib, w, test, context, baseline, bias, ppls, rotation_bench)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
