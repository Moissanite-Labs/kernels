import json,gzip,hashlib
from pathlib import Path

def save(path,data):
    target=Path(f'raw/{path}.gz')
    with target.open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),4,mtime=0))

def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def recipes():
    return [f'w{w}d{d}' for d in (0,1) for w in (15,35,70,0)]

def calibrated(seed,head,name):
    from copy import deepcopy
    import torch,numpy as np
    from models import digest,require
    r=deepcopy(head)
    info=json.loads(Path(f'raw/fit-{name}-{seed}.json').read_bytes())
    path=Path(f'weights/{name}-{seed}.npz')
    require(info['file']==filehash(path) and digest(head)==info['initial'],'seed')
    with torch.no_grad(),np.load(path) as weights:
        for k,v in r.named_parameters():
            v.copy_(torch.from_numpy(weights[k]))
    require(digest(r)==info['final'],'checkpoint')
    return r.eval()
