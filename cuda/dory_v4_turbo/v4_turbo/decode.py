"""One prompt per session. Only the target writes the committed prefix."""

import hashlib
import importlib.util
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from . import native
from .chunk import chunked
from .lookup import check_parity, commit_length, draft, index

WIDTH = 8
STORES = ("conv_states", "recurrent_states", "key_cache", "value_cache")
REQUIRED = {
    "config.json": "90c3845241ff3cbeeee0888bded6aae735b53e53e3814bae9eed420a1f3d5345",
    "configuration_dory2.py": "b92d14d2c14eb23d7b7eed9cb98ce5972f6d54b6eac719b7735ad622a6080a55",
    "dory_lut4_v4.py": "15bf229c9407a90a5c333b41ba8e2106a7e4901acbd4dbc9cad1703398d1b718",
    "model.safetensors": "58042494b1ed744d2aa2bf0e50cb095127e6d30e18afe3cb06068e13ecdfccee",
    "modeling_dory2.py": "4c7ebd4c2aabe2d48fea9739d20a683c63bdd0052a24197946f8eeba18f6cecf",
    "tokenizer.json": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
}


def load_runtime(root):
    for name, expected in REQUIRED.items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Expected the v4 LUT4 release file {name}")
    spec = importlib.util.spec_from_file_location(
        "dory_lut4_v4", root / "dory_lut4_v4.py"
    )
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    return runtime


def encode(tokenizer, text):
    # Match the benchmark's single user turn with thinking disabled.
    msg = (
        "<|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    return [1] + tokenizer.encode(msg, add_special_tokens=False).ids


def fingerprint(cache):
    h = hashlib.sha256()
    for name in STORES:
        for _, t in sorted(getattr(cache, name).items()):
            h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


class Session:
    def __init__(self, model, ids, limit):
        self.model, self.ids, self.limit = model, ids, limit
        prefix = torch.tensor([ids[:-1]], device="cuda")
        cache = sys.modules[type(model).__module__].Dory2Cache(kv_cache_mode="per_loop")
        model.model(input_ids=prefix, past_key_values=cache, num_loops=4)
        cache.tokens = prefix.size(1)
        self.cache = cache
        cache.axis = torch.arange(len(ids) - 1 + limit, device="cuda")
        self.pos = cache.position = cache.axis.new_zeros(1)
        self.current = self.pos.new_zeros((1, 1))
        for store in (cache.key_cache, cache.value_cache):
            for key, v in store.items():
                store[key] = F.pad(v, (0, 0, 0, limit))
        self.initial = [
            (t, t.clone()) for name in STORES for t in getattr(cache, name).values()
        ]
        conditions = model.model.loop_conditions(4)
        compute = model.model.loop_conditions
        model.model.loop_conditions = lambda count: (
            conditions if count == 4 else compute(count)
        )
        self.snapshot_bytes = 0

    def reset(self):
        for dst, original in self.initial:
            dst.copy_(original)
        self.pos.fill_(len(self.ids) - 1)
        self.current.fill_(self.ids[-1])

    def capture(self, call):
        stream = torch.cuda.current_stream()
        self.reset()
        call()
        self.reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            call()
        self.reset()
        graph.replay()
        stream.synchronize()
        return graph

    def logits(self, ids):
        hidden = self.model.model(
            input_ids=ids, past_key_values=self.cache, num_loops=4
        )[0]
        return self.model.lm_head(hidden)[0]

    def scalar(self):
        self.scores = self.logits(self.current)
        top = self.scores.argmax(-1).masked_fill(~self.scores.isfinite().all(), -1)
        self.current.copy_(top.view(1, 1))
        self.pos.add_(1)

    def trace(self, steps):
        self.reset()
        rows = []
        for _ in range(steps):
            self.full.replay()
            rows.append(self.scores.clone())
        return torch.cat(rows).cpu()

    def capture_verifier(self):
        cache = self.cache
        states = {
            (i, k): t
            for i, name in enumerate(STORES[:2])
            for k, t in getattr(cache, name).items()
        }
        hist = {key: t.new_empty(WIDTH + 1, *t.shape) for key, t in states.items()}
        self.history = hist
        self.snapshot_bytes = sum(t.nbytes for t in hist.values())
        self.inputs = self.pos.new_zeros((1, WIDTH))
        self.verified = self.pos.new_empty(WIDTH)
        self.count = self.pos.new_ones(1)

        def verify():
            with chunked(self.model.model, cache, WIDTH, hist):
                scores = self.logits(self.inputs)
                self.verified.copy_(
                    scores.argmax(-1).masked_fill(~scores.isfinite().all(-1), -1)
                )

        def commit():
            # Snapshot i follows i inputs. Slot zero is never committed.
            for key, t in states.items():
                t.copy_(hist[key].index_select(0, self.count)[0])
            self.pos.add_(self.count)
            future = (cache.axis >= self.pos).view(1, 1, -1, 1)
            for store in (cache.key_cache, cache.value_cache):
                for t in store.values():
                    t.masked_fill_(future, 0)
            self.current.copy_(self.verified.index_select(0, self.count - 1).view(1, 1))

        self.block = self.capture(verify)
        self.restore = self.capture(commit)

    def generate(self, mode):
        self.reset()
        history = self.ids.copy()
        stop = len(history) + self.limit
        blocks = accepted = rejected = 0
        torch.cuda.synchronize()
        start = time.monotonic()
        table = index(self.ids, WIDTH) if mode == "suffix-pld" else None
        while len(history) < stop:
            p = (
                draft(table, history)
                if table and len(history) + WIDTH <= stop
                else None
            )
            if p is None:
                self.full.replay()
                predictions = [self.current.item()]
                n = 1
            else:
                self.inputs.copy_(torch.tensor([[history[-1], *p]], dtype=torch.long))
                self.block.replay()
                predictions = self.verified.tolist()
                committed = n = commit_length(p, predictions)
                blocks += 1
                rejected += int(n < WIDTH)
            if min(predictions) < 0:
                raise ArithmeticError("Non-finite target logits")
            for i in range(n):
                if predictions[i] in (2, 11):
                    n = i + 1
                    break
            if p is not None:
                accepted += min(n, committed - 1)
                if n == WIDTH:
                    self.current.copy_(self.verified[-1:])
                    self.pos.add_(WIDTH)
                else:
                    self.count.fill_(n)
                    self.restore.replay()
            history.extend(predictions[:n])
            if history[-1] in (2, 11):
                break
        torch.cuda.synchronize()
        end = time.monotonic()
        native.check(self.pos.item() == len(history) - 1, "Cache cursor mismatch")
        ids = history[len(self.ids) :]
        return {
            "ids": ids,
            "tokens": len(ids),
            "start": start,
            "end": end,
            "tok_s": len(ids) / (end - start),
            "blocks": blocks,
            "accepted": accepted,
            "rejected_blocks": rejected,
        }


@torch.inference_mode()
def run(root, prompt, limit, mode="turbo", parity=False, logit_steps=0):
    if limit <= 0 or not prompt.strip() or mode not in ("turbo", "suffix-pld"):
        raise ValueError("Expected a prompt, positive budget and valid mode")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError(
            "An NVIDIA GPU with compute capability 8.0 or later is required"
        )
    root = Path(root).resolve()
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    runtime = load_runtime(root)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = encode(tokenizer, prompt)
    if len(ids) + limit > 262144:
        raise ValueError("Requested context exceeds the model configuration")
    native.library()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    result = {"prompt_tokens": len(ids), "runs": {}}
    with torch.cuda.stream(stream):
        model = runtime.load_packed(root, "cuda")
        native.prepare(model, runtime)
        session = Session(model, ids, limit)
        if logit_steps:
            steps = min(limit, logit_steps)
            session.full = session.capture(session.scalar)
            ref = session.trace(steps)
            del session.full
        native.install(model, runtime)
        session.full = session.capture(session.scalar)
        if logit_steps:
            actual = session.trace(steps)
            diff = (ref.float() - actual.float()).abs().max().item()
            result.update(
                max_abs_logit_diff=diff,
                logit_steps=steps,
                logit_count=ref.numel(),
                identical_logit_bytes=torch.equal(
                    ref.view(torch.uint8), actual.view(torch.uint8)
                ),
            )
            native.check(
                diff == 0 and result["identical_logit_bytes"], "v4 logit mismatch"
            )
        if (parity or mode == "suffix-pld") and limit >= WIDTH:
            session.capture_verifier()
        result["snapshot_bytes"] = session.snapshot_bytes
        for name in ("turbo", "suffix-pld") if parity else (mode,):
            row = result["runs"][name] = session.generate(name)
            if parity:
                row["cache_sha256"] = fingerprint(session.cache)
        if parity:
            left, right = result["runs"].values()
            check_parity(left["ids"], right["ids"])
            native.check(
                left["cache_sha256"] == right["cache_sha256"], "Cache mismatch"
            )
            result.update(matched_tokens=left["tokens"], greedy_flips=0)
    stream.synchronize()
    return tokenizer.decode(
        result["runs"][mode]["ids"], skip_special_tokens=True
    ), result
