"""Anchor the scored candidate, then compare a fresh load of the sealed directory."""

import hashlib
import importlib.util

import torch
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from common import check, digest, read, root, save, tmp
from decode import timing
from evaluate import batches, windows


def run(s, mode):
    winner = read("selection.json")["winner"]
    folder = tmp / winner if mode == "anchor" else root
    info = read("build-" + winner + ".json")
    check(digest(folder / "model.safetensors") == info["model_sha256"], "checkpoint hash")
    spec = importlib.util.spec_from_file_location("standalone", root / "dory_lut4_v4.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.load_packed(folder, "cuda")
    ids, meta = windows("test", 2048)
    x, y = next(batches(ids))
    h = model.model(input_ids=x, num_loops=4)[0].flatten(0, 1)
    logits, loss = hashlib.sha256(), hashlib.sha256()
    total = 0.0
    for j in range(0, len(y), 128):
        z = model.lm_head(h[j : j + 128])
        nll = -z.float().log_softmax(-1).gather(1, y[j : j + 128, None]).flatten()
        logits.update(z.view(torch.int16).cpu().numpy().tobytes())
        loss.update(nll.cpu().numpy().tobytes())
        total += nll.double().sum().item()
        del z, nll
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))

    def generate(prompt, n, warmup, stop, model=model):
        words = []
        x = torch.tensor([[1] + tok.encode(prompt, add_special_tokens=False).ids], device="cuda")
        past = None
        for step in range(1 + warmup + n):
            out = model(
                input_ids=x,
                past_key_values=past,
                use_cache=True,
                kv_cache_mode="per_loop",
                num_loops=4,
                logits_to_keep=1,
            )
            past = out.past_key_values
            check(out.logits.isfinite().all().item(), "nonfinite")
            x = out.logits[0, -1].argmax().reshape(1, 1)
            if step <= warmup:
                continue
            if stop and x.item() in (2, 11):
                break
            words.append(x.item())
        return words


    tokens = generate(timing, 128, 8, False)
    template = ImmutableSandboxedEnvironment().from_string((root / "chat_template.jinja").read_text())
    prompt = "If the volume of a fixed quantity of ideal gas is halved at constant temperature, what happens to its pressure? Explain why in one sentence."
    formatted = template.render(
        messages=[dict(role="user", content=prompt)], add_generation_prompt=True, enable_thinking=False
    )
    chat = list(
        mod.generate(
            model,
            torch.tensor([[1] + tok.encode(formatted, add_special_tokens=False).ids], device="cuda"),
            64,
        )
    )
    text = tok.decode(chat)
    print(text)
    check(text.strip() and "\ufffd" not in text, "bad chat")
    record = dict(
        **meta,
        model_sha256=info["model_sha256"],
        logits_sha256=logits.hexdigest(),
        loss_sha256=loss.hexdigest(),
        nll_sum=total,
        greedy=tokens,
        prompt=prompt,
        answer=text,
        chat_ids=chat,
    )
    if mode == "cold":
        check(record == read("anchor.json"), "reload mismatch")
        check(
            tokens == read("interleaved.json")["runs"]["v4"]["repeats"][0]["tokens"],
            "benchmark mismatch",
        )
    save(mode + ".json", record)
    del generate, model, ids, x, y, h
