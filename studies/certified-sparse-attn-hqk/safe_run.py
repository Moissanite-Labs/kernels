"""Exit discipline for GPU workers, including exceptions with live frames."""

import gc
import sys
import traceback
import torch


def run(fn):
    failed = False
    try:
        with torch.inference_mode():
            fn()
    except BaseException:
        traceback.print_exc()
        failed = True
    finally:
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            n = torch.cuda.memory_allocated()
            print("memory_allocated =", n, flush=True)
            if n:
                raise RuntimeError("CUDA allocations remain")
    if failed:
        sys.exit(1)
