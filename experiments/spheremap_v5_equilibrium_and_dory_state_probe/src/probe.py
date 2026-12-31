import torch
from data import check, snapshot, wiki


def run(s, mode):
    for name in ["qwen", "gemma"]:
        root = snapshot(name)
        print(name, root.name, (root / "model.safetensors").stat().st_size)
    for split in ("train", "validation", "test"):
        print(split, wiki(split)[1])
    a = torch.randn(1024, 1024, device="cuda")
    check(torch.isfinite(a @ a).all().item(), "compute")
    print(torch.__version__, torch.cuda.get_device_name(), torch.version.cuda)
