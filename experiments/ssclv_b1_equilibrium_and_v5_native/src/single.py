"""Second implementation after profiling the cost of extra device copies."""

import json
from pathlib import Path
import torch
from data import save, check
from loops import train, examples, evaluate
from equilibrium import benchmark


def run(s, mode):
    dataset, test, _ = examples()
    s.tokens = 0
    report = {}
    for seed in (11, 22, 33):
        previous = json.loads(Path(f"equilibrium-{seed}.json").read_text())
        models = {}
        for arm in ("S", "B"):
            model = train(arm, seed, dataset)
            s.tokens += len(dataset) * 4
            with torch.inference_mode():
                check(
                    evaluate(model, test, arm) == previous["arms"][arm]["quality"],
                    "training parity",
                )
            s.tokens += len(test)
            models[arm] = model
        with torch.inference_mode():
            report[seed] = benchmark(s, models, test, 1, seed, True, mode == "warm")
        save("single-" + mode + ".json", report)
