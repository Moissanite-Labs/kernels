"""Tiny CPU-only counterfactuals on the actual PyTorch modules."""
import torch
from arms_spec import ARMS, D
from graph_ledger import Ledger, Event
from reader import Reader, pack, extract


@torch.inference_mode()
def check_modules():
    first = b"Azra spoke to Bo."
    for name, spec in ARMS.items():
        net = Reader(name, D).eval()
        snap = (("Axel", 0, "Zora"), ("Bora", 0, "Yara"))
        def forward(suffix, memory):
            rows = pack([first, suffix], spec.mode)
            w, c, _ = net.encode(rows)
            tags, gates, virtual = net.heads(w, c, [memory, ()])
            return tags[0], gates[0], virtual
        a, b, _ = forward(b"Ivan came.", ())
        c, d, _ = forward(b"Otto left.", ())
        if not a.equal(c) or not b.equal(d):
            raise ValueError("later clause changed earlier output")
        e, f, v = forward(b"Ivan came.", snap)
        if spec.feedback:
            if e.shape[0] != a.shape[0]+4 or b.equal(f) or [x[0] for x in v[0]] != ["Axel","Zora","Bora","Yara"]:
                raise ValueError("feedback has no effect")
        elif not e.equal(a) or not f.equal(b):
            raise ValueError("unplanned feedback")
    # Test one virtual subject, ordered multi-hop query and live retraction.
    def logits(*labels):
        return [[int(i == t) for i in range(6)] for t in labels]
    tab = Ledger()
    tab.apply(Event("WRITE", "Bora", 0, "Yara"))
    event = extract(["Yara","post","Bora"], logits(2,3,1), [0,0,1,0])
    if tab.apply(event).effect != "DELETED":
        raise ValueError("copy or delete")
    query = extract(["role","post","Bora"], logits(4,3,1), [], True)
    if query != ("Bora", (0,1)):
        raise ValueError("query order")
