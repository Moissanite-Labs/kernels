from bridge import ROOT, runtime, prefill
from data import save, check, wiki
from tokenizers import Tokenizer
import torch


def run(s, mode):
    m = runtime.load_packed(ROOT, "cuda")
    ids = (
        Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        .encode(wiki("validation")[0][:2000], add_special_tokens=False)
        .ids
    )
    tokens = torch.tensor([[1] + ids[:33]], device="cuda")
    net = m.model
    results = {}
    for depth in (2, 3):

        def trial(change):
            c = prefill(m, tokens[:, :32])

            def advance(t):
                m(
                    input_ids=t,
                    past_key_values=c,
                    use_cache=True,
                    num_loops=4,
                    kv_cache_mode="per_loop",
                    logits_to_keep=1,
                )

            advance(tokens[:, 32:33])
            stores = (c.conv_states, c.recurrent_states, c.key_cache, c.value_cache)
            count = 0
            if change:
                for store in stores:
                    for slot, buf in store.items():
                        if slot >= depth * 52:
                            buf.zero_()
                            count += buf.numel()
            states = []
            original = net.loop_seam.exit

            def hook(*args, **kw):
                z = original(*args, **kw)
                states.append(z.clone())
                return z

            net.loop_seam.exit = hook
            try:
                advance(tokens[:, 33:])
            finally:
                del net.loop_seam.exit
            check(len(states) == 4, "depth")
            return count, states[:depth] + [
                t
                for store in stores
                for k, t in sorted(store.items())
                if k < 38 or 52 <= k < 52 * depth
            ]

        _, ref = trial(False)
        n, test = trial(True)
        check(n > 0, "late cache")
        diffs = [
            (a.float() - b.float()).abs().max().item()
            for a, b in zip(ref, test, strict=True)
        ]
        results[str(depth)] = dict(
            zeroed=n, hidden=diffs[:depth], cache=diffs[depth:], max_abs_diff=max(diffs)
        )
        print(depth, n, max(diffs))
    s.tokens = 136
    save("independence-" + mode + ".json", results)
