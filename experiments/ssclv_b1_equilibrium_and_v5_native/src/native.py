"""Independent binary decisions using the unmodified decision wrapper and template."""

from pathlib import Path
import random
from models import Source, read
from data import check, save, digest


def pairs():
    g = random.Random(37219)
    scenarios = [
        (
            "parcel",
            "fee",
            "days",
            "Minimize the fee plus twice the number of days.",
            1,
            2,
        ),
        ("project", "benefit", "cost", "Maximize benefit minus cost.", -1, 1),
        (
            "contract",
            "months",
            "monthly rate",
            "Minimize the total cost over the term.",
            0,
            0,
        ),
        (
            "route",
            "minutes",
            "changes",
            "Minimize minutes plus five minutes per change.",
            1,
            5,
        ),
    ]
    for name, x, y, rule, a, b in scenarios:

        def cost(z):
            return a * z[0] + b * z[1] if a else z[0] * z[1]

        for j in range(32):
            while True:
                rows = [[g.randrange(2, 25), g.randrange(1, 10)] for _ in range(2)]
                if cost(rows[0]) != cost(rows[1]) and (
                    j % 4 < 2
                    or (rows[0][0] - rows[1][0])
                    * (rows[0][1] - rows[1][1])
                    * (a * b or 1)
                    < 0
                ):
                    break
            rows.sort(key=cost, reverse=bool(j % 2))
            state = " ".join(
                f"{name.title()} {label} has {x} {u} and {y} {v}."
                for label, (u, v) in zip(("Red", "Blue"), rows)
            )
            q = dict(
                type="choice",
                instructions=f"Which {name} should I choose? " + rule,
                criteria=dict(red="Choose Red", blue="Choose Blue"),
            )
            yield dict(state=state, questions=dict(selection=q)), j % 2


def run(s, mode):
    src = Source(mode)
    selected = read(Path("quality-dense.json"))["sweep"]["v5"]["selected"]
    records, labels = zip(*pairs())
    check(len(set(t["state"] for t in records)) == 128, "duplicate")
    report = dict(
        requests=records, answers=labels, scores={}, selected=selected, evidence={}
    )
    s.tokens = 0
    for arm in ("bf16", "v3", "nf", "v5"):
        model, _ = src.load(selected if arm == "v5" else arm, causal=False)
        check(
            not model.model.config.is_causal
            and all(not layer.self_attn.is_causal for layer in model.model.layers),
            "bidirectional",
        )
        tok = model._get_decision_tokenizer()
        scores = report["scores"][arm] = []
        sizes = []
        hashes = []
        first = []

        def observe(mod, args, output):
            if len(first) < 2:
                first.append(output.last_hidden_state[0, 0].float().cpu())

        hook = model.model.register_forward_hook(observe)
        for request in records:
            (batch,) = model.prepare_decisions(
                request,
                tokenizer=tok,
                decision_attention_layout="state_sees_own_question",
            )
            inp = batch.model_inputs
            hashes.append(digest(inp["input_ids"].numpy().tobytes()))
            if len(hashes) == 1:
                initial = inp["input_ids"][0, :1].tolist()
            if len(hashes) == 2:
                check(initial == inp["input_ids"][0, :1].tolist(), "shared prefix")
            (z,) = model.decide(**inp)
            check(z.numel() == 2 and z.isfinite().all().item(), "choice readout")
            scores.append(z.double().softmax(0).tolist())
            sizes.append(inp["input_ids"].numel())
            s.tokens += sizes[-1]
            if len(scores) % 16 == 0:
                print(arm, len(scores), flush=True)
        hook.remove()
        delta = (first[0] - first[1]).abs().max().item()
        check(delta > 0, "prefix must depend on later tokens")
        report["evidence"][arm] = dict(
            shared=initial,
            first_hidden_change=delta,
            noncausal_layers=sum(
                not layer.self_attn.is_causal for layer in model.model.layers
            ),
        )
        check(report.setdefault("input_sha", hashes) == hashes, "rendered prompts")
        check(report.setdefault("lengths", sizes) == sizes, "token lengths")
        save("native-dense.json", report)
        del model
