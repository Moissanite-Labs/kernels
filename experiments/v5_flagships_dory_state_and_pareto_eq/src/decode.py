"""One device at a time, reloading outside each timed window."""

import gc
from pathlib import Path
import torch
from models import Source, read
from data import check, timed, save
from quality import inputs


def greedy(m, ids, hybrid):
    if hybrid:

        def forward(ids, cache):
            out = m(
                input_ids=ids,
                past_key_values=cache,
                use_cache=True,
                num_loops=4,
                kv_cache_mode="per_loop",
                logits_to_keep=1,
            )
            return out.logits[0, -1], out.past_key_values
    else:

        def forward(ids, cache):
            out = m.model(input_ids=ids, cache=cache, use_cache=True)
            return m.lm_head(out.last_hidden_state[:, -1])[0], out.cache

    z, cache = forward(ids, None)
    item = z.argmax().reshape(1, 1)

    def step():
        nonlocal item, cache
        logits, cache = forward(item, cache)
        check(logits.isfinite().all().item(), "decode finite")
        item = logits.argmax().reshape(1, 1)
        return item

    return step


def bench(s, src, arm, prompt):
    if arm == "native":
        m = src.rt.load_packed(src.root, "cuda")
    else:
        m, _ = src.load(arm, True)
    warm = greedy(m, prompt, src.hybrid)
    warm()
    del warm
    if src.hybrid and arm != "bf16":
        cache = m(
            input_ids=prompt,
            use_cache=True,
            num_loops=4,
            kv_cache_mode="per_loop",
            logits_to_keep=1,
        )
        runner = src.rt.GraphDecode(
            m, cache.logits[0, -1].argmax().reshape(1, 1), cache.past_key_values, 64
        )
        step = runner.step
    else:
        step = greedy(m, prompt, src.hybrid)
    tokens = []

    def generate():
        for _ in range(64):
            tokens.append(step())

    row = timed(s, 64, generate)
    row.update(
        ids=torch.cat(tokens).flatten().tolist(),
        peak_mib=max(
            t.memory_mib for t in s.samples if row["start"] <= t.t <= row["end"]
        ),
    )
    return row


def run(s, mode):
    src = Source(mode)
    quality = read(Path("quality-" + mode + ".json"))
    arms = ["nf", src.base_arm, "v5"]
    if src.hybrid:
        extra = read(Path("quality-robust.json"))
        arms += ["allnf", "alleq0", "allv5", "robust", "expanded", "native"]
        original = src.cache
    arms += ["bf16"]
    report = dict(runs=[])
    prompt = inputs(src, {})[-1][0, :32]
    prompt = torch.cat((torch.tensor([1]), prompt)).cuda()[None]
    report["prompt"] = prompt.flatten().tolist()
    for j in range(5):
        for arm in arms[j:] + arms[:j]:
            key = quality["sweep"].get(arm, {}).get("selected", arm)
            if src.hybrid:
                src.cache = original
                if arm in ("robust", "expanded"):
                    src.cache = original.with_name("robust")
                    key = extra["sweep"]["v5" if arm == "robust" else "allv5"][
                        "selected"
                    ]
            row = bench(s, src, key, prompt)
            row.update(round=j, arm=arm)
            for prev in report["runs"]:
                if prev["arm"] == arm:
                    check(prev["ids"] == row["ids"], "repeat mismatch")
            report["runs"].append(row)
            print(
                j, arm, row["tps"], row["energy_tok_per_j"], row["peak_mib"], flush=True
            )
            save("decode-" + mode + ".json", report)
            gc.collect()
            torch.cuda.empty_cache()
