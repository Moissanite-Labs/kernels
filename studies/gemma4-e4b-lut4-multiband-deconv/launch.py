import gc, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import torch


def run():
    check(
        os.environ["HF_HUB_OFFLINE"] == "1"
        and os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True",
        "env",
    )
    check(sha(TMP / "data.json") == read(RES / "overlap.json")["data_sha256"], "data")
    data = read(TMP / "data.json")
    torch.cuda.init()
    print(torch.cuda.get_device_name(), torch.cuda.mem_get_info(), flush=True)
    name = sys.argv[1]
    with torch.inference_mode():
        return __import__(name).run(data, *sys.argv[2:])


if __name__ == "__main__":
    start = time.time()
    label = "_".join(sys.argv[1:])
    info = {"args": sys.argv[1:], "pid": os.getpid(), "start": start}
    try:
        info["result"] = run()
        save(RES / (label + ".json"), info)
    finally:
        if torch.cuda.is_initialized():
            gc.collect()
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            info.update(
                cleanup_bytes=torch.cuda.memory_allocated(),
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                seconds=time.time() - start,
            )
            print(label, info["cleanup_bytes"], info["peak_mib"], info["seconds"])
            save(RES / (label + ".json"), info)
            if "result" in info:
                check(info["cleanup_bytes"] == 0, "cleanup")
