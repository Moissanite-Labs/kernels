import torch
from data import timed, save
from models import Source
from quality import split, free
from collections import Counter


def prompt_for(src):
    ids = split(src, {}, "test", 180224, 256)[0, :32]
    return torch.cat((torch.tensor([1]), ids)).cuda()[None]


def forward(m, prompt):
    return m(
        input_ids=prompt,
        use_cache=True,
        num_loops=4,
        kv_cache_mode="per_loop",
        logits_to_keep=1,
    )


def setup(src, model, prompt, n):
    warm = forward(model, prompt)
    model(
        input_ids=warm.logits[0, -1].argmax().view(1, 1),
        past_key_values=warm.past_key_values,
        use_cache=True,
        num_loops=4,
        kv_cache_mode="per_loop",
        logits_to_keep=1,
    )
    del warm
    pre = forward(model, prompt)
    return src.rt.GraphDecode(
        model, pre.logits[0, -1].argmax().view(1, 1), pre.past_key_values, n
    )
