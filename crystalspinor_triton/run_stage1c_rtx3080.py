#!/usr/bin/env python3
"""fused benchmark guarded 900-second RTX 3080 Laptop protocol."""
from __future__ import annotations

from collections import defaultdict
import csv
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import crystalspinor_model_v1c as model

SEEDS = (101, 202, 303)
TASKS = ("bytes", "recall", "reasoning")
TRAIN_SECONDS = 60
BATCH, MICRO, TRAIN_STEPS = 32, 32, 450
VRAM = int(2.5 * 2**30)
MODES = {"fp32": None, "q115_nearest": model.NEAREST,
         "q115_truncate": model.TRUNCATE, "w8a8": None, "feedback": model.FEEDBACK, "row_pow2": model.NEAREST}
OUTPUT = Path(os.environ.get("SPINOR_BENCH_OUTPUT", "results")).resolve()
VERDICT = OUTPUT / "campaign.json"
KERNEL_RESULTS = OUTPUT / "kernel_benchmark.json"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def rng(task, seed, sample):
    return np.random.default_rng(np.random.SeedSequence([20261225, TASKS.index(task) + 1, seed, sample]))


def corpus(smoke):
    if smoke:
        data = np.frombuffer(bytes(range(32, 128)) * 64, dtype=np.uint8)
        return data[:4096], data[4096:5120], data[5120:], {"source": "CPU smoke fixture"}
    cache = Path(os.environ.get("SPINOR_BENCH_CORPUS", "corpus"))
    expected = json.loads((HERE / "BENCHMARK_RESULTS.json").read_text())["dataset"]["source_sha256"]
    val_path, test_path = (cache / f"wikitext2_{part}.txt" for part in ("val", "test"))
    val, test = val_path.read_bytes(), test_path.read_bytes()
    for path, content in ((val_path, val), (test_path, test)):
        require(hashlib.sha256(content).hexdigest() == expected[path.name],
                f"Unexpected corpus bytes in {path.name}")
    split = test.index(b"\n", len(test) - 131072) + 1
    train, held = val + b"\n" + test[:split], test[split:]

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    return tuple(np.frombuffer(part, dtype=np.uint8) for part in (train, held[:16384], held[16384:])) + ({
        "source": "WikiText-2 byte split with disjoint calibration",
        "source_sha256": {val_path.name: digest(val), test_path.name: digest(test)},
        "test_split_byte": split, "calibration_bytes": 16384, "train_sha256": digest(train),
        "calibration_sha256": digest(held[:16384]), "eval_sha256": digest(held[16384:]),
    },)


def lm_batch(stream, random, batch, length):
    starts = random.integers(0, len(stream) - length, size=batch)
    strip = stream[starts[:, None] + np.arange(length + 1)]
    return strip[:, :-1], strip[:, 1:], None


def recall_batch(random, batch, length, needles=1, decoy=False):
    require(length >= 24 and 1 <= needles <= 8, "Invalid recall length or number of needles")
    x = random.integers(32, 64, size=(batch, length))
    x[:, 0] = 113
    slots = np.arange(4 if length < 64 else 8, min(length - 11, 41), 4)
    require(len(slots) >= needles, "Recall layout has too few binding slots")
    positions = np.sort(np.stack([random.choice(slots, needles, replace=False) for _ in range(batch)]), axis=-1)
    keys = np.stack([random.choice(16, needles, replace=False) for _ in range(batch)])
    values = random.integers(0, 16, (batch, needles))
    rows = np.arange(batch)
    choice = random.integers(0, needles, batch)
    wanted = values[rows, choice].copy()
    if decoy:
        # Independently redraw the written values while keeping the old answer.
        redraw = random.integers(0, 16, values.shape)
        values = redraw
    x[rows[:, None], positions] = 80 + keys
    x[rows[:, None], positions + 1] = 96 + values
    x[:, length - 9] = 112
    x[:, length - 8] = 80 + keys[rows, choice]
    return x, 96 + wanted, length - 8


def mod_step(value, leaf, modulus):
    return (value + leaf) % modulus


def math_batch(random, batch, depths, length=128):
    """Balanced operations, uniform independent leaves and addition/XOR at every node."""
    require(length >= 2 * depths[1] + 2, "Math expression does not fit")
    # Padding follows a sequence-final answer marker for each row, and is causal-masked
    # implicitly because only states at the row's marker enter the objective.
    x = np.full((batch, length), 127, dtype=np.int64)
    target, pos = np.empty(batch, dtype=np.int64), np.empty(batch, dtype=np.int64)
    for i in range(batch):
        parity = i % 2
        modulus = 2 if parity else 5
        depth = int(random.integers(depths[0], depths[1] + 1))
        value = int(random.integers(modulus))
        expr = [120 + value]
        for _ in range(depth):
            leaf = int(random.integers(modulus))
            other = [120 + leaf]
            expr = (expr + other if random.integers(2) else other + expr) + [114 if parity else 115]
            value = mod_step(value, leaf, modulus)
        x[i, :len(expr)] = expr
        x[i, len(expr)] = 118 if parity else 119
        target[i], pos[i] = 120 + value, len(expr)
    return x, target, pos


def batch_for(task, seed, sample, stream, batch, length, needles=1, decoy=False, depths=(1, 4)):
    random = rng(task, seed, sample)
    if task == "bytes":
        return lm_batch(stream, random, batch, length)
    if task == "recall":
        return recall_batch(random, batch, length, needles, decoy)
    return math_batch(random, batch, depths, length)


def to_device(batch, device, slice_rows=slice(None)):
    x, y, position = batch
    x = torch.as_tensor(x[slice_rows].copy(), dtype=torch.long, device=device)
    y = torch.as_tensor(y[slice_rows].copy(), dtype=torch.long, device=device)
    if isinstance(position, np.ndarray):
        position = torch.as_tensor(position[slice_rows], device=device)
        position = (torch.arange(len(x), device=device), position)
    return x, y, position


def task_logits(net, state, ids, target, position, task, linear, boundary):
    logits = net.readout(state, position, linear, boundary)
    if task == "recall":
        return logits[:, 96:112], target - 96
    if task == "reasoning":
        parity = ids[position] == 118
        logits = logits[:, 120:125].masked_fill(
            parity[:, None] & (torch.arange(5, device=ids.device) >= 2), -torch.inf)
        return logits, target - 120
    return logits, target


def train_update(net, optimizer, task, seed, index, stream, device, smoke=False):
    length, count, micro = (32, 4, 2) if smoke else (256, BATCH, MICRO)
    needles = 1 if smoke else (1, 4, 8)[(index // len(TASKS)) % 3]
    batch = batch_for(task, seed, index, stream, count, length, needles=needles)
    optimizer.param_groups[0]["lr"] = .003 * (1 + math.cos(math.pi * index / TRAIN_STEPS)) / 2
    optimizer.zero_grad(set_to_none=True)
    linear = model.mixed_linear if device.type == "cuda" else model.direct_linear
    losses = []
    for start in range(0, count, micro):
        ids, target, position = to_device(batch, device, slice(start, start + micro))
        anchor = net.embed(ids)
        state = anchor
        for _ in range(4):
            state = net.refine(state, anchor, linear)
        logits, target = task_logits(net, state, ids, target, position, task, linear,
                                     model.identity_boundary)
        loss = F.cross_entropy(logits.flatten(0, -2), target.flatten())
        (loss / (count // micro)).backward()
        losses.append(loss.detach())
    norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    require(bool(norm.isfinite().item()), f"Nonfinite training gradient in {task}/{seed}/{index}")
    require(math.isfinite(loss.item()), "Nonfinite loss")
    optimizer.step()
    return torch.stack(losses).mean().item(), count * length


class Audit:
    """Collect device-side reductions and copy grouped statistics when the run ends."""
    def __init__(self):
        self.groups = defaultdict(list)
        self.rate_pairs = []
        self.denominators = []
        self.crest = []
        self.dynamic = False
        self.stick = []

    def __call__(self, name, before, after, lsb):
        finite = before.isfinite()
        absolute = torch.where(finite, before.abs(), 0)
        q115 = name != "w8a8"
        low, high = (-32768, 32767) if q115 else (-127, 127)
        if name == "ewald_store":
            low, high = -16384, 16383
        ratio = before / lsb
        residual = torch.where(finite, ((before - after) / lsb).abs(), 0)
        stats = torch.stack((absolute.amax(), residual.amax(),
                             ((ratio < low) | (ratio > high)).sum().double(), (~(finite & after.isfinite())).sum()))
        self.groups[name].append((stats, before.numel()))

    def stuck(self, old, raw, new):
        changed = old.ne(0) & old.ne(raw)
        self.stick.append(torch.stack(((changed & new.eq(old)).sum(), changed.sum())))

    def kernel(self, name, stats, count):
        if stats.shape[1] == 6:
            self.stick.append(stats[:, 4:].to(torch.int64).sum(0))
            stats = stats[:, :4]
        reduced = torch.cat((stats[:, :2].amax(0), stats[:, 2:].sum(0, dtype=torch.float64)))
        self.groups[name].append((reduced, count))

    def rates(self, rate):
        # For code 1 and 2, compare both rounding rules on the same live rates.
        self.rate_pairs.append(torch.stack((torch.round(rate).eq(1).sum(),
                                            (2 * rate).round().eq(2).sum(),
                                            rate.trunc().eq(1).sum(),
                                            (2 * rate).trunc().eq(2).sum(),
                                            rate.new_tensor(rate.numel(), dtype=torch.int64))))

    def report(self):
        result = {}
        for name, values in self.groups.items():
            reduced = torch.stack([stats for stats, _ in values])
            peak, residual = reduced[:, :2].amax(0).tolist()
            clips, nonfinite = reduced[:, 2:].sum(0,dtype=torch.float64).tolist()
            result[name] = {"pre_store_peak": peak, "max_residual_lsb": residual,
                            "saturation": int(clips), "nonfinite": int(nonfinite),
                            "values": sum(count for _, count in values)}
        if self.rate_pairs:
            n1, n2, t1, t2, total = torch.stack(self.rate_pairs).sum(0).tolist()
            result["r_stick"] = {"nearest_code1": n1, "nearest_code2": n2,
                                 "truncate_code1": t1, "truncate_code2": t2, "rates": total}
        if self.stick:
            same, changed = torch.stack(self.stick).sum(0).tolist()
            result["live_stick"] = dict(stuck=same, eligible=changed,
                                        fraction=same/changed if changed else None)
        if self.crest:
            result["sphere_crest_max"] = torch.stack(self.crest).amax().item()
        if self.denominators:
            result["hopf_denominator_min"] = torch.stack(self.denominators).amin().item()
        return result


class Precision:
    def __init__(self, name, frozen=None, collect=None):
        self.name, self.frozen, self.collect = name, frozen, collect
        self.weights = {}
        self.audit = Audit()
        self.audit.legacy_scale = True  # Preserve the measured row policy in the campaign.
        self.audit.dynamic = name == "row_pow2"

    def linear(self, module, x, *, weight=None):
        if self.collect is not None:
            peak = x.abs().amax()
            self.collect[module] = torch.maximum(self.collect.get(module, peak), peak)
        xw = module.weight if weight is None else weight
        if self.name == "fp32":
            return F.linear(x, xw, module.bias)
        if module not in self.weights:
            if self.name == "w8a8":
                groups = F.pad(xw, (0, (-xw.shape[-1]) % 128)).unflatten(-1, (-1, 128))
                peak = groups.abs().amax(-1, keepdim=True)
                scale = torch.where(peak > 0, peak / 127, 1)
                quant = ((groups / scale).round().clamp(-127, 127) * scale).flatten(1)[:, :xw.shape[-1]]
                bias = module.bias
            else:
                quant, scale = model.benchmark_linear_q115(xw)
                self.audit("linear_weight", xw, quant, scale * model.LSB)
                bias = module.bias
                if bias is not None:
                    quant_bias, bias_scale = model.benchmark_linear_q115(bias)
                    self.audit("linear_bias", bias, quant_bias, bias_scale * model.LSB)
                    bias = quant_bias
            self.weights[module] = quant, bias
        quant, bias = self.weights[module]
        if self.name == "w8a8":
            peak = x.abs().amax()
            scale = torch.where(peak > 0, peak / 127, 1)
            activated = (x / scale).round().clamp(-127, 127) * scale
            self.audit("w8a8", x, activated, scale)
            return F.linear(activated, quant, bias)
        activated, scale = model.benchmark_linear_q115(x)
        self.audit("linear_input", x, activated, scale * model.LSB)
        raw = F.linear(activated, quant, bias)
        stored, out_scale = model.benchmark_linear_q115(raw)
        self.audit("linear_output", raw, stored, out_scale * model.LSB)
        return stored

    def boundary(self, name, x):
        # Both Q1.15 variants share the linear and sphere policy. Only recurrent
        # stores differ, so the comparison can isolate their effect on BPB.
        if MODES[self.name] is None:
            return x
        sphere = x.unflatten(-1, (-1, 3))
        crest = sphere.abs().amax(-1) / sphere.square().mean(-1).clamp_min(1e-30).sqrt()
        self.audit.crest.append(crest.amax())
        quant = model.q115(x)
        self.audit(name, x, quant, model.LSB)
        return quant


def eval_cases(seed, stream, smoke):
    sizes = (16, 32, 64) if smoke else (256, 512, 1024)
    # Use the same long blocks and scored positions at every context length.
    big = sizes[-1]
    count = 1 if smoke else 8
    strip = lm_batch(stream, rng("bytes", seed, 10001), count, big)
    for length in sizes:
        yield "bytes", str(length), (strip[0].reshape(-1, length), strip[1].reshape(-1, length), None), (4,)
    for needles in ((1,) if smoke else (1, 4, 8)):
        yield "recall", f"recall_{needles}", recall_batch(rng("recall", seed, 10001 + needles),
                                                     2 if smoke else 32, big, needles), (4,)
    x,y,pos = recall_batch(rng("recall", seed, 10002), 2 if smoke else 32, big, 1)
    perm = rng("recall", seed, 10040).permutation(len(y))
    x[:, :44] = x[perm, :44]
    yield "recall", "permutation", (x, y, pos), (4,)
    # Same record layout, same queries and same scored old values as the paired recall set.
    yield "recall", "decoy_1", recall_batch(rng("recall", seed, 10002), 2 if smoke else 32, big, 1, True), (4,)
    for label, depths in (("id", (1, 4)), ("ood", (5, 8))):
        size = 4 if smoke else 32
        yield "reasoning", label, math_batch(rng("reasoning", seed, 10001 + depths[0]), size, depths, 32), (1, 4, 8, 12)


def eval_one(net, task, batch, depths, precision, device, smoke, settings):
    out = {k: [] for k in depths}
    micro = 2 if smoke else 16
    linear, boundary = precision.linear, precision.boundary
    for offset in range(0, len(batch[0]), micro):
        ids, target, position = to_device(batch, device, slice(offset, offset + micro))
        anchor = net.embed(ids, boundary)
        state = anchor
        bad = torch.zeros((),dtype=torch.int64,device=device)
        for k in range(1, max(depths) + 1):
            state = net.refine(state, anchor, linear, boundary, mode=MODES[precision.name],
                               audit=precision.audit if MODES[precision.name] else None,
                               **settings)
            bad += (~state.isfinite()).sum()
            if k not in out:
                continue
            logits, y = task_logits(net, state, ids, target, position, task, linear, boundary)
            correct = logits.argmax(-1).eq(y)
            loss = F.cross_entropy(logits.flatten(0, -2), y.flatten(), reduction="sum")
            margin = logits.topk(2, dim=-1).values.diff(dim=-1).abs().sum()
            row = [loss, correct.sum(), loss.new_tensor(y.numel()), margin]
            if task == "reasoning":
                parity = ids[position] == 118
                row += [(correct & parity).sum(), parity.sum(), (correct & ~parity).sum(), (~parity).sum()]
            out[k].append(torch.stack(row))
        require(not bad.item(), "Nonfinite evaluation state")
    result = {}
    for k, rows in out.items():
        loss, correct, total, margin, *separate = torch.stack(rows).sum(0).tolist()
        require(math.isfinite(loss) and math.isfinite(margin), f"Nonfinite loss or margin in {task} at K={k}")
        row = {"n": int(total), "correct": int(correct), "accuracy": correct / total,
               "mean_logit_margin": margin / total}
        if task == "bytes":
            row["bpb"] = loss / total / math.log(2)
        if separate:
            row["parity_accuracy"] = separate[0] / separate[1]
            row["mod5_accuracy"] = separate[2] / separate[3]
        result[str(k)] = row
    return result


@torch.inference_mode()
def recovery(net, ids, settings):
    anchor = net.embed(ids)
    state = anchor
    for _ in range(4):
        state = net.refine(state, anchor, **settings)
    spin = state.unflatten(-1, (-1, 3))
    vector = torch.arange(spin.numel(), device=spin.device, dtype=spin.dtype).reshape_as(spin)
    vector = (0.732 * vector).sin()
    tangent = F.normalize(vector - (vector * spin).sum(-1, keepdim=True) * spin, dim=-1)
    kicked = (math.cos(.01) * spin + math.sin(.01) * tangent).flatten(-2)
    if not hasattr(net,"cfg"):
        kicked = state + .01 * F.normalize(vector,dim=-1).flatten(-2)
    distance = torch.linalg.vector_norm(state - kicked).clamp_min(1e-30)
    for _ in range(4):
        # Fuse the two copies in the independent batch dimension.
        state, kicked = net.refine(torch.cat((state, kicked)), torch.cat((anchor, anchor)),
                                  **settings).chunk(2)
    gain = (torch.linalg.vector_norm(state - kicked) / distance).item()
    return math.log(max(gain, 1e-30)) / 4 if math.isfinite(gain) else None


def replay(net, ids, depth, *, seam, mode=None, alpha_recip=1.0, zero_bank=False):
    state = net.initial_state(len(ids), depth, mode, zero_bank=zero_bank)
    outputs = []
    for tick, event in enumerate(ids.unbind(1)):
        if tick == seam:
            serialized = io.BytesIO()
            torch.save({"tick": state.tick, "layers": [tuple(layer) for layer in state.layers]}, serialized)
            serialized.seek(0)
            checkpoint = torch.load(serialized, map_location=ids.device, weights_only=True)
            restored = model.StreamState(checkpoint["tick"], tuple(model.LayerState(*p)
                                                                    for p in checkpoint["layers"]))
            # Replay a rejected write from the same immutable input state, then roll back.
            net.step((event + 1) % 256, restored, mode=mode, alpha_recip=alpha_recip, zero_bank=zero_bank)
            state = restored
        out, state = net.step(event, state, mode=mode, alpha_recip=alpha_recip, zero_bank=zero_bank)
        outputs.append(out)
    return torch.stack(outputs, 1), state


def equal_carries(left, right):
    if left.tick != right.tick or len(left.layers) != len(right.layers):
        return False
    for a, b in zip(left.layers, right.layers):
        if not torch.equal(a.spin, b.spin):
            return False
        if (a.bank is None) != (b.bank is None):
            return False
        if a.bank is not None and not torch.equal(a.bank, b.bank):
            return False
    return True


@torch.inference_mode()
def replay_checks(device, smoke, out, check_budget):
    torch.random.default_generator.manual_seed(101)
    net = model.model_for("spinor_wy").to(device).eval()
    ids = torch.arange(34, device=device).reshape(2, 17)
    depth = 2 if smoke else 4
    for name, decay, zero_bank, mode in (
        ("zero_bank_rollback", 1.0, True, None), ("decay_rollback", .85, False, None),
        ("quantised_rollback", 1.0, False, model.NEAREST),
    ):
        check_budget()
        streamed, carry = replay(net, ids, depth, seam=8, mode=mode,
                                 alpha_recip=decay, zero_bank=zero_bank)
        direct, direct_carry = replay(net, ids, depth, seam=-1, mode=mode,
                                      alpha_recip=decay, zero_bank=zero_bank)
        exact = torch.equal(streamed, direct) and equal_carries(carry, direct_carry)
        require(exact, f"{name} changed after serialization and rollback")
        anchor = net.embed(ids)
        state = anchor
        for _ in range(depth):
            state = net.refine(state, anchor, mode=mode, alpha_recip=decay, zero_bank=zero_bank)
        whole = net.readout(state)
        diff = (whole - streamed).abs().amax().item()
        tolerance = 1e-5 if mode is None else .01
        require(diff < tolerance, f"{name} streaming trajectory mismatch of {diff}")
        carry_values = sum(s.spin.numel() + (s.bank.numel() if s.bank is not None else 0)
                           for s in carry.layers)
        out[name] = {"passed": True, "serialization_replay_bit_exact": exact,
                     "whole_sequence_max_logit_error": diff,
                     "whole_sequence_decisions_equal": bool(torch.equal(whole.argmax(-1), streamed.argmax(-1))),
                     "whole_sequence_tolerance": tolerance, "allocated_carry_bytes": carry_values * 4 + 8,
                     "q115_grid_equivalent_carry_bytes": carry_values * 2 + 8 if mode else None}
        if mode:
            require(all(torch.equal(layer.spin, model.q115(layer.spin)) and
                        (layer.bank is None or torch.equal(layer.bank, model.q411(layer.bank)))
                        for layer in carry.layers), "quantised_rollback state escaped Q1.15 grid")
    check_budget()
    # Static orthogonal keys. With beta=1 each write is an exact overwrite, and
    # a same-tick query exposes any accidental read-before-write implementation.
    key = torch.eye(4, device=device).repeat(4, 1).reshape(1, 16, 1, 4)
    value = torch.arange(1, 17, device=device, dtype=torch.float32).reshape(1, 16, 1, 1) / 32
    gate = torch.ones_like(value[..., 0])
    bank = key.new_zeros(1, 1, 1, 4)
    before, after = [], []
    for k, v, g in zip(key.unbind(1), value.unbind(1), gate.unbind(1)):
        old, _ = model.ewald_write(k, k, v, g, bank, read_before_write=True)
        result, bank = model.ewald_write(k, k, v, g, bank)
        before.append(old)
        after.append(result)
    whole, final = (model.ewald_delta_triton if key.is_cuda else model.ewald_delta_chunked)(key, key, value, gate, chunk_size=4)
    require(torch.equal(whole, value) and torch.equal(whole, torch.stack(after, 1))
            and torch.equal(final, bank) and not torch.equal(whole, torch.stack(before, 1)),
            "overwrite_read_order read-after-write or static key control failed")
    out["overwrite_read_order"] = {"passed": True, "static_key_bit_exact": True, "read_before_write_detected": True}

    check_budget()
    out["rounding_stickiness"] = sticking_probe(device)
    # Gamma=0, H=s'(t) on an equatorial circle. Frozen-field exact slices
    # converge to the moving-field trajectory as the sampling step shrinks.
    errors = []
    for n in (8, 32, 128):
        t = torch.arange(n, dtype=torch.float64, device=device) / n
        field = torch.stack((-t.sin(), t.cos(), torch.zeros_like(t)), -1)[None, :, None]
        u, b, _ = model.build_pcs_factors(field, 1.0, 0.0, 1 / n)
        start = model.lift(field.new_tensor([[[1., 0., 0.]]]))
        path, _ = model.pcs_wy_scan_chunked(u, b, start)
        error = torch.linalg.vector_norm(path[0, -1, 0] -
                                         field.new_tensor((math.cos(1), math.sin(1), 0))).item()
        errors.append(error)
    require(errors[2] < errors[1] < errors[0] and errors[2] < .01, "Moving-field probe failed")
    out["moving_field"] = {"passed": True, "moving_field_gamma0_errors": errors}


def sticking_probe(device):
    # A real PCS slice with a constant protected component and a contracting
    # component resolves the signed scalar witness inside the actual PCS store.
    codes = torch.arange(-2, 3, dtype=torch.float32, device=device)
    psi = torch.zeros(1, len(codes), 2, 2, device=device)
    psi[..., 0, 0] = .5
    psi[..., 1, 0] = codes * model.LSB
    field = torch.zeros(1, 12, len(codes), 3, device=device)
    field[..., 2] = 1
    u, beta, _ = model.build_pcs_factors(field, -math.log(.8), 0.)
    matrix = model.pcs_matrices(u, beta)
    output = {}
    for mode in (model.NEAREST, model.TRUNCATE):
        audit = Audit()
        path, _ = model.pcs_recurrent(matrix, psi, mode, 16, audit)
        final = (path[0, -1, :, 1, 0] / model.LSB).int().tolist()
        first = (path[0, 0, :, 1, 0] / model.LSB).int().tolist()
        output[mode] = {"first_codes": first, "final_codes": final,
                        "fixed_count": sum(x == y for x, y in zip(range(-2, 3), first)),
                        "audit": audit.report()}
    require(output[model.NEAREST]["final_codes"] == [-2, -1, 0, 1, 2]
            and output[model.TRUNCATE]["final_codes"] == [0] * 5,
            "rounding_stickiness scalar PCS recurrence did not separate rounding modes")
    return {"passed": True, "q": "4/5", "fixture_codes": output}


class NVMLSampler:
    def __init__(self):
        self.points = []
        self.peak_mib = 0.
        self.proc = subprocess.Popen(["nvidia-smi", "-i", selected_gpu(), "--query-gpu=power.draw,memory.used",
                                      "--format=csv,noheader,nounits", "-lms", "100"],
                                     stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self.capture, daemon=True)
        self.thread.start()

    def capture(self):
        for row in csv.reader(self.proc.stdout):
            try:
                watts, memory = map(float, row)
            except ValueError:
                continue
            if math.isfinite(watts) and math.isfinite(memory):
                self.points.append((time.monotonic(), watts, memory))
                self.peak_mib = max(self.peak_mib, memory)

    def finish(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=2)
        self.thread.join(timeout=2)
        self.proc.stdout.close()
        points = self.points[:]
        energy = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(points, points[1:]))
        span = points[-1][0] - points[0][0] if len(points) > 1 else 0
        return {"method": "NVML through nvidia-smi, 100 ms, gross board power",
                "samples": len(points), "span_s": span, "joules": energy if span else None,
                "mean_w": energy / span if span else None, "peak_w": max((p[1] for p in points), default=None),
                "peak_vram_mib": self.peak_mib}


def selected_gpu():
    selector = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(selector.isascii() and selector.isdecimal(), "Select one GPU with CUDA_VISIBLE_DEVICES")
    return selector


def gpu_snapshot():
    gpu = subprocess.check_output(["nvidia-smi", "-i", selected_gpu(), "--query-gpu=name,memory.total,memory.used",
                                   "--format=csv,noheader,nounits"], text=True, timeout=5)
    name, total, used = (part.strip() for part in next(csv.reader([gpu])))
    raw = subprocess.check_output(["nvidia-smi", "-i", selected_gpu(), "--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"], text=True, timeout=5)
    return {"name": name, "total_mib": int(total), "used_mib": int(used),
            "compute_pids": [int(pid) for pid in raw.splitlines() if pid.strip()]}


def bracket(target, probe):
    """Joint fit on calibration data only. Bisect sign changes on both axes."""
    grid = {}
    def evaluate(g,dt):
        if (g,dt) not in grid:
            value = probe(state_gain=g,dt=dt)
            require(value is not None and math.isfinite(value), "nonfinite calibration")
            grid[g,dt] = dict(settings=dict(state_gain=g,dt=dt),fit_lambda=value)
        return grid[g,dt]["fit_lambda"]-target
    gains = (.25,.5,1.,2.,4.)
    times = (.25,.5,1.,2.)
    for g in gains:
        for d in times:
            evaluate(g,d)
    edges = []
    for g in gains:
        edges.extend(((g,d),(g,e)) for d,e in zip(times,times[1:]))
    for d in times:
        edges.extend(((g,d),(h,d)) for g,h in zip(gains,gains[1:]))
    brackets = [(a,b) for a,b in edges if evaluate(*a)*evaluate(*b)<=0]
    for a,b in brackets:
        for _ in range(9):
            if min(abs(evaluate(*a)),abs(evaluate(*b)))<=.001:
                break
            mid = tuple((x+y)/2 for x,y in zip(a,b))
            if evaluate(*a)*evaluate(*mid)<=0:
                b = mid
            else:
                a = mid
    best = min(grid.values(),key=lambda p:abs(p["fit_lambda"]-target))
    return dict(fit_target=target,brackets=brackets,grid=list(grid.values()),selected=best)


def probes(seed, stream, device, sample):
    return {task:to_device(batch_for(task,seed,sample,stream,2,32 if task=="reasoning" else 256,
                                     depths=(5,8)),device)[0] for task in TASKS}


@torch.inference_mode()
def calibrate(a,b,seed,cal,held,device):
    ids = probes(seed,cal,device,20001)
    fit = torch.cat([F.pad(v,(0,256-v.shape[1]),value=127) for v in ids.values()])
    item = bracket(recovery(a,fit,{}),lambda **cfg:recovery(b,fit,cfg))
    cfg = item["selected"]["settings"]
    item["heldout"] = {}
    for task,x in probes(seed,held,device,20002).items():
        l1,l4 = recovery(a,x,{}),recovery(b,x,cfg)
        gap = abs(l1-l4)
        item["heldout"][task] = dict(l1_lambda=l1,l4_lambda=l4,abs_delta=gap,
            matched=gap<=.05 and max(l1,l4)<0, strict_match=gap<=.02 and max(l1,l4)<0)
    item["dt_2p5_finite"] = {}
    for name,net,params in (("spinor_wy",a,{}),("no_precession",b,cfg)):
        anchor = net.embed(ids["reasoning"])
        state = anchor
        for _ in range(12):
            state = net.refine(state,anchor,**{**params,"dt":2.5*params.get("dt",.5)})
        item["dt_2p5_finite"][name] = bool(net.readout(state).isfinite().all())
    return item


def compile_glue():
    cls = model.CrystalSpinorBlockV1C
    return {name:torch.compile(getattr(cls,name),dynamic=False,fullgraph=True)
            for name in ("bank_inputs","mix","factors")}


def training_pair(arm,seed,device,glue):
    torch.random.default_generator.manual_seed(seed)
    net = model.model_for(arm).to(device)
    if arm!="rope_sdpa":
        for block in net.blocks:
            for name,func in glue.items():
                setattr(block,name,func.__get__(block,type(block)))
    return net,torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=True)


def save(payload,path):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def energy(points,start,end,tokens):
    samples = [p for p in points if start<=p[0]<=end]
    require(len(samples)>=2, "Insufficient board power observations")
    trace = [(start,*samples[0][1:]),*samples,(end,*samples[-1][1:])]
    j = sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(trace,trace[1:]))
    return dict(samples=len(samples),nvml_avg_power_w=j/(end-start),energy_j_per_tok=j/tokens,
                energy_tok_per_j=tokens/j,energy_wh_run=j/3600,
                peak_vram_mib=max(p[2] for p in samples))


def guarded(script,path,fn,timeout,worker):
    selected_gpu()
    require(os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True",
            "Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if worker:
        torch.set_num_threads(2)
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(2.2/8.,0)
        torch.cuda.reset_peak_memory_stats(device)
        sampler = NVMLSampler()
        data = json.loads(path.read_text())
        import traceback
        failure = None
        try:
            fn(device,data,sampler)
            torch.cuda.synchronize()
            data["worker_complete"] = True
        except Exception:
            failure = data["interruption"] = traceback.format_exc()
        finally:
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            data.update(peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(),
                        torch_allocated_after_teardown_bytes=torch.cuda.memory_allocated(),
                        telemetry=sampler.finish())
            save(data,path)
        if failure:
            raise RuntimeError(failure)
        return data
    start = time.monotonic()
    initial = gpu_snapshot()
    require(initial["total_mib"]>=8192 and initial["used_mib"]<50 and not initial["compute_pids"],str(initial))
    save(dict(status="PARTIAL",initial_gpu=initial,torch=torch.__version__),path)
    try:
        proc = subprocess.run([sys.executable,"-I","-B",str(script),*sys.argv[1:],"--worker"],
                              timeout=timeout,env=dict(os.environ,TRITON_DEFAULT_FP_FUSION="1"))
        ok = proc.returncode==0
    except subprocess.TimeoutExpired:
        ok = False
    data = json.loads(path.read_text())
    for _ in range(10):
        post = gpu_snapshot()
        if post["used_mib"]<50 and not post["compute_pids"]:
            break
        time.sleep(.2)
    teardown = (data.get("torch_allocated_after_teardown_bytes")==0 and post["used_mib"]<50
                and not post["compute_pids"])
    data.update(post_exit_gpu=post,teardown_verified=teardown,elapsed_s=time.monotonic()-start)
    save(data,path)
    print("teardown",teardown,post,flush=True)
    require(ok and teardown and data.get("worker_complete"),"Guarded run incomplete")
    data["status"] = "COMPLETE"
    save(data,path)
    return data

def clear():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def train(arm,seed,glue,device,stream,sampler):
    clear()
    torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    net,opt = training_pair(arm,seed,device,glue)
    losses = {key:[] for key in TASKS}
    tokens = 0
    for step in range(TRAIN_STEPS):
        if step%3==0:
            now = time.monotonic()
            if step and now+1.2*(now-cycle)>=start+TRAIN_SECONDS:
                break
            cycle = now
        task = TASKS[step%3]
        loss,count = train_update(net,opt,task,seed,step,stream,device)
        losses[task].append(loss)
        tokens += count
        if sampler.peak_mib>2560 or torch.cuda.max_memory_reserved()>VRAM:
            raise RuntimeError("2.5 GiB memory budget exhausted")
    torch.cuda.synchronize()
    end = time.monotonic()
    weights = {k:v.detach().cpu() for k,v in net.state_dict().items()}
    require(all(x.isfinite().all() for x in weights.values()),"nonfinite learned tensor")
    steps = {task:len(seq) for task,seq in losses.items()}
    row = dict(arm=arm,seed=seed,steps=steps,updates=sum(steps.values()),tokens=tokens,
               losses=losses,train_seconds=end-start,tokens_per_s=tokens/(end-start),
               peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(),
               train_nonfinite=0,eval={},**energy(sampler.points,start,end,tokens))
    return weights,row


@torch.inference_mode()
def evaluate(net,row,stream,cfg,device):
    seed = row["seed"]
    row["lambda_L"] = {k:recovery(net,x,cfg) for k,x in probes(seed,stream,device,20002).items()}
    row["kick_recovery_pct"] = {k:100*(1-math.exp(4*v)) for k,v in row["lambda_L"].items()}
    for mode in MODES:
        # rope_sdpa has no PCS. local_bank and rope_sdpa have no persistent Ewald bank.
        if (row["arm"]=="rope_sdpa" and mode in ("feedback","q115_truncate") or
                row["arm"] in ("local_bank","rope_sdpa") and mode=="row_pow2"):
            continue
        p = Precision(mode)
        out = row["eval"][mode] = {}
        for task,case,batch,depths in eval_cases(seed,stream,False):
            out.setdefault(task,{})[case] = eval_one(net,task,batch,depths,p,device,False,cfg)
        out["audit"] = p.audit.report()
        out["workspace_nonfinite"] = 0
        if sampler_limit_exceeded():
            raise RuntimeError("Evaluation exceeded allocator limit")


def sampler_limit_exceeded():
    return torch.cuda.max_memory_reserved()>VRAM


def campaign(device,data,sampler):
    def expired(*_):
        raise RuntimeError("Campaign wall budget exhausted")
    signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,880)
    start = time.monotonic()
    stream,cal,held,dataset = corpus(False)
    kernel_results = json.loads(KERNEL_RESULTS.read_text())
    require(kernel_results["teardown_verified"] and max(kernel_results["errors"].values())<1e-4
            and kernel_results["benchmark"]["tokens_per_s"]>=50000,"kernel benchmark failed")
    data.update(seeds=SEEDS,arms=model.ARMS,parameters=model.arm_counts(),dataset=dataset,
                batch=BATCH,micro=MICRO,train_length=256,train_steps=TRAIN_STEPS,
                replay_checks={},calibration={},runs=[],kernel_results=kernel_results,
                source_sha256={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest()
                               for n in ("crystalspinor_model_v1c.py","triton_crystalspinor_kernels.py",
                                         "run_stage1c_rtx3080.py","test_crystalspinor_cpu.py")})
    replay_checks(device,False,data["replay_checks"],lambda:None)
    glue = compile_glue()
    for arm in model.ARMS:
        net,opt = training_pair(arm,101,device,glue)
        for i,task in enumerate(TASKS):
            train_update(net,opt,task,101,i,stream,device)
        del net,opt
        clear()
    data["warmup_seconds"] = time.monotonic()-start
    print("warmup",data["warmup_seconds"],flush=True)
    weights = {}
    for seed in SEEDS:
        for arm in model.ARMS:
            weights[seed,arm],row = train(arm,seed,glue,device,stream,sampler)
            data["runs"].append(row)
            print(arm,seed,row["updates"],row["tokens_per_s"],row["peak_vram_mib"],
                  time.monotonic()-start,flush=True)
            save(data,VERDICT)
    clear()
    def load(seed,arm):
        net = model.model_for(arm)
        net.load_state_dict(weights[seed,arm])
        return net.to(device).eval()
    for seed in SEEDS:
        fit = calibrate(load(seed,"spinor_wy"),load(seed,"no_precession"),seed,cal,held,device)
        data["calibration"][str(seed)] = fit
        print(seed,fit["selected"],fit["heldout"],flush=True)
        save(data,VERDICT)
    for row in data["runs"]:
        arm,seed = row["arm"],row["seed"]
        cfg = data["calibration"][str(seed)]["selected"]["settings"] if arm=="no_precession" else {}
        evaluate(load(seed,arm),row,held,cfg,device)
        print("eval",arm,seed,time.monotonic()-start,flush=True)
        save(data,VERDICT)
    signal.setitimer(signal.ITIMER_REAL,0)


def trace(device):
    k = torch.randn(2,32,2,32,device=device)
    k = model.project_unit_sphere(k).requires_grad_()
    v = torch.randn(2,32,2,48,device=device,requires_grad=True)
    g = torch.full((2,32,2),.5,device=device,requires_grad=True)
    u = model.unit_spinor(torch.randn(2,32,5,2,2,device=device)).requires_grad_()
    b = torch.full((2,32,5,2),.1,device=device,requires_grad=True)
    p = u[:,0].detach().contiguous().requires_grad_()
    def call():
        y,f = model.pcs_wy_scan_triton(u,b,p)
        z,h = model.ewald_delta_triton(k,k,v,g)
        torch.autograd.grad((y,f,z,h),(u,b,p,k,v,g),tuple(torch.ones_like(x) for x in (y,f,z,h)))
    call()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    names = [x.name for x in prof.events() if str(x.device_type).endswith("CUDA")]
    check(not any("bmm" in x.name.lower() or "cublas" in x.name.lower() for x in prof.events()),"bmm")
    scans = [n for n in names if any(key in n for key in ("_pcs_fwd","_pcs_bwd","_ewald"))]
    check(len(scans)==4,f"Expected four scan launches, got {names}")
    return scans


def gpu(device,data,sampler):
    data["errors"] = parity(device)
    check(len(data["errors"]) == 86, "short parity count")
    data["launch_trace"] = trace(device)
    data["replay_checks"] = {}
    replay_checks(device,False,data["replay_checks"],lambda:None)
    train, _, _, _ = corpus(False)
    glue = compile_glue()
    net,opt = training_pair("spinor_wy",101,device,glue)
    for i in range(3):
        train_update(net,opt,TASKS[i],101,i,train,device)
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(3,21):
        train_update(net,opt,TASKS[i%3],101,i,train,device)
    torch.cuda.synchronize()
    end = time.monotonic()
    tokens = 18*32*256
    rate = tokens/(end-start)
    data["benchmark"] = dict(tokens_per_s=rate,unfused_baseline_tokens_per_s=2650.88,speedup=rate/2650.88,
                             **energy(sampler.points,start,end,tokens))
    del net,opt
    gc.collect()
    torch.cuda.empty_cache()
    net = model.model_for("spinor_wy").to(device).eval()
    with torch.inference_mode():
        for mode in MODES:
            precision = Precision(mode)
            ids = torch.arange(64,device=device).reshape(2,32)
            state = net.embed(ids,precision.boundary)
            y = net.refine(state,state,precision.linear,precision.boundary,
                           mode=MODES[mode],audit=precision.audit)
            check(y.isfinite().all(),mode)
            data.setdefault("store_smoke",{})[mode] = precision.audit.report()
    check(rate>=50000,"profile before training campaign")


def long_parity(device):
    torch.random.default_generator.manual_seed(202)
    errors = {}
    for t in (256,1024):
        def rand(*shape):
            return torch.randn(*shape).to(device)
        u = model.unit_spinor(rand(1,t,3,2,2))
        beta = model.stable_beta(rand(1,t,3).abs()*.1,rand(1,t,3)*.1)
        spin = model.unit_spinor(rand(1,3,2,2))
        k,q = [model.project_unit_sphere(rand(1,t,1,32)) for _ in range(2)]
        value = rand(1,t,1,32).tanh()
        gate = rand(1,t,1).sigmoid()
        bank = rand(1,1,32,32)*.05
        for name,inputs in (("pcs",(u,beta,spin)),("bank32",(k,q,value,gate,bank))):
            args = [x.requires_grad_() for x in inputs]
            ref = [x.detach().double().requires_grad_() for x in inputs]
            if name=="pcs":
                out = model.pcs_wy_scan_triton(*args)
                expected = reference_pcs(*ref)
            else:
                out = model.ewald_delta_triton(*args[:4],m0=args[4])
                expected = reference_bank(*ref,1.)
            w = [rand(*x.shape)/math.sqrt(t) for x in out]
            grad = torch.autograd.grad(out,args,w)
            gold = torch.autograd.grad(expected,ref,[x.double() for x in w])
            for side,result,target in (("fwd",out,expected),("bwd",grad,gold)):
                for i,(actual,want) in enumerate(zip(result,target)):
                    errors[f"{name}/{t}/{side}/{i}"] = (actual.double()-want).abs().amax().item()
    require(all(x<1.e-4 for x in errors.values()),str(errors))
    require(len(errors) == 24, "long parity count")
    return errors


def endpoint_gpu(device,result,_sampler):
    result["long_parity"] = long_parity(device)
    values = cases(device)
    n = len(values)
    keys = torch.zeros(n,1,1,32,device=device)
    keys[...,0] = 1
    val = values[:,None,None,None].expand(n,1,1,48).contiguous()
    bank = torch.zeros(n,1,48,32,device=device)
    audit = Audit()
    audit.dynamic = True
    y,final_bank = model.ewald_recurrent(keys,keys,val,torch.ones_like(val[...,0]),bank,1.,model.NEAREST,audit)
    # Independent binary64 oracle using exact exponent extraction.
    def oracle(x):
        scale = math.ldexp(1.,math.frexp(abs(x))[1]-1)
        while x < -scale or x > scale*(1-model.LSB):
            scale *= 2
        return round(x*32768/scale)*scale*model.LSB
    expected = torch.tensor([oracle(x) for x in values.tolist()],dtype=torch.float64,
                            device=device)[:,None,None,None].expand_as(val)
    result["audit"] = audit.report()
    result["cases"] = n
    result["max_error"] = (y.double()-expected).abs().max().item()
    if result["max_error"]:
        bad = (y.double()!=expected).nonzero()[0].tolist()
        raise RuntimeError(f"Mismatch {bad} for {values[bad[0]]}: {y[tuple(bad)]} vs {expected[tuple(bad)]}")
    require(result["max_error"]==0 and not result["audit"]["ewald_pow2"]["saturation"]
                and not result["audit"]["ewald_pow2"]["nonfinite"],"endpoint mismatch")
    # Random nonorthogonal 1024-tick bank, using all heads and 48 value rows.
    torch.random.default_generator.manual_seed(1234)
    k,q = (model.project_unit_sphere(torch.randn(8,1024,4,32).to(device)) for _ in range(2))
    v = torch.rand(8,1024,4,48).to(device)*2-1
    g = torch.rand(8,1024,4).to(device)
    for dynamic in (True,False):
        audit = Audit()
        audit.dynamic = dynamic
        y,final_bank = model.ewald_recurrent(k,q,v,g,k.new_zeros(8,4,48,32),1.,model.NEAREST,audit)
        info = audit.report()["ewald_pow2" if dynamic else "ewald_store"]
        result["row" if dynamic else "static"] = info
        require(info["nonfinite"]==info["saturation"]==0 and y.isfinite().all() and final_bank.isfinite().all(),
                    "long-bank stress failed")


if __name__ == "__main__":
    from test_crystalspinor_cpu import cases, check, parity, reference_bank, reference_pcs

    modes = {
        "kernels": (KERNEL_RESULTS, gpu, 260),
        "campaign": (VERDICT, campaign, 892),
        "endpoints": (OUTPUT / "endpoints.json", endpoint_gpu, 100),
    }
    args = sys.argv[1:]
    worker = args[-1:] == ["--worker"]
    if worker:
        args.pop()
    require(len(args) == 1 and args[0] in modes, "Choose kernels, campaign or endpoints")
    path, entry, timeout = modes[args[0]]
    payload = guarded(__file__, path, entry, timeout, worker)
    if not worker and args[0] == "campaign":
        from summarize_campaign import validate, reduce_rows
        validate(payload)
        reduce_rows(payload)
        save(payload, VERDICT)
        print(payload["verdict"], payload["gates"], payload["stores"])
