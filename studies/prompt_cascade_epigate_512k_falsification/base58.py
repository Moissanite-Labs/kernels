"""One-seed semantic transfer with shared Instruct proposals, no refitting."""

from test58 import *


@torch.inference_mode()
def run(stage, board, label):
    enc = Frozen("base", label)
    arm = obj("LOCK.json")["arm"]
    seed = SEEDS[0]
    for part in PARTS:
        select(part)
        held, bank = texts(seed)
        data = one(prefix(seed) + ".data.gz")
        ops = list(map(operand, data["ptr"]))
        z = ask(enc, held + bank, ops, [arm], parameters(seed))
        store(prefix(seed) + ".base.gz", [z])
    enc.finish()
    del enc.net, enc
