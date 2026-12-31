"""Optional CPU comparison to original saved features. No tensors are exported."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import torch.nn.functional as F


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit(root):
    source = json.loads((Path(__file__).parent / "fixtures/source.json").read_bytes())
    pins = {s[66:]: s[:64] for s in (root / "SHA256SUMS").read_text().splitlines()}
    torch.set_num_threads(1)

    def read(name):
        f = root / name
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        require(pins[name] == digest == source["files"].get(name, digest), name)
        return f

    lock = json.loads(read("LOCK.json").read_bytes())
    for seed in (24017, 24043, 24089):
        key = f"smol{seed}"
        head = torch.load(read(f"raw/{key}.pt"), map_location="cpu", weights_only=True)
        choice = lock["choices"][key]
        params = [v[choice["layer"]] for v in head[choice["variant"]]]
        base = f"raw/parity{seed}."
        def array(ext):
            return torch.from_file(str(read(base+ext)), size=(root/(base+ext)).stat().st_size//4)
        def gate(z):
            return torch.where(z[:, 0].double()-z[:, 1:].amax(1).double() >= choice["a"], 0,
                               torch.where(z[:, 2].double()-z[:, 1].double() >= choice["d"], 2, 1))
        x = array("features").view(640, 960)
        z = ((x-params[0])/params[1]) @ params[2]+params[3]
        if len(params) > 4:
            z = z.relu() @ params[4]+params[5]
        prev = array("logits").view(640, 3)
        ev = json.loads(read(base+"json").read_bytes())[0]["events"]
        require(gate(z).equal(gate(prev)) and gate(z).equal(torch.tensor(ev).view(-1, 5)[:, 4]), "gate drift")
        ptr = head["ptr"]
        px = array("px").view(16, 24, 960)
        h = F.linear(F.normalize(px, dim=-1)*31, ptr["proj.weight"])
        windows = F.pad(h, (0, 0, 2, 2)).unfold(1, 5, 1).flatten(2)
        h = F.linear(windows, ptr["head.0.weight"], ptr["head.0.bias"]).relu()
        logits = F.linear(h, ptr["head.2.weight"], ptr["head.2.bias"])
        original = array("tags").view(640, 24, 6)[:16]
        require(logits.argmax(-1).equal(original.argmax(-1)), "tag drift")
        for a, b in ((z, prev), (logits, original)):
            require(torch.isfinite(a).all() and (a-b).abs().max() < 0.0001, "score drift")
        yield dict(seed=seed, gates=640, pointer_clauses=16, decisions_changed=0,
                   max_gate_difference=(z-prev).abs().max().item(),
                   max_tag_difference=(logits-original).abs().max().item())


if __name__ == "__main__":
    print(json.dumps(list(audit(Path(sys.argv[1]))), sort_keys=True, indent=2))
