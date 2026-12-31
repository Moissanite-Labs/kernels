"""Packed CUDA ledger ABI and bounded batches."""

import ctypes as C
from engine55 import *

lib = C.CDLL(str(Path("build/ledger48.so").resolve()))
lib.apply_events.argtypes = [C.c_void_p] * 3 + [C.c_int] * 3 + [C.c_void_p]
lib.apply_events.restype = None


def ptrs(*tensors):
    check(all(x.is_contiguous() and x.is_cuda for x in tensors), "device layout")
    return [x.data_ptr() for x in tensors]


def scan(state, events, mode=2):
    b, n, width = events.shape
    check(
        width == 5
        and state.shape == (b, 640)
        and state.dtype == torch.uint8
        and events.dtype == torch.int64
        and mode in range(3),
        "ledger",
    )
    out = torch.empty(b, n, 2, device="cuda", dtype=torch.int64)
    lib.apply_events(*ptrs(state, events, out), b, n, mode, torch.cuda.current_stream().cuda_stream)
    return out


def empty(b):
    return torch.zeros(b, 640, device="cuda", dtype=torch.uint8)


from fixtures48 import *
from semantic58 import *
def heads(seed,hybrid=False):
    state=torch.load('raw/instruct'+str(seed)+'.pt',map_location='cpu',weights_only=True)
    def get(cls,k):
        net=cls(1536)
        net.load_state_dict(state[k])
        return net.eval().requires_grad_(False).cuda()
    p=dict(ptr=get(Pointer,'ptr'))
    if hybrid:
        p.update(fact=get(Binary,'fact'),time=get(Binary,'time'))
    return p
def chosen(seed):
    lock=obj('LOCK.json')
    arm=lock['arm']
    return dict(**heads(seed),arm=arm,w=lock['fits'][arm]['thresholds'])
def scan_chunks(state,ev):
    return torch.cat([scan(state,x[None])[0] for x in cuda(ev).split(256)]).tolist()
