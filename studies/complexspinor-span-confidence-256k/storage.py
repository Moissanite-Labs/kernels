import json,gzip,hashlib
from pathlib import Path

def save(path,data):
    target=Path(f'raw/{path}.gz')
    with target.open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),4,mtime=0))

def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(gzip.decompress(Path(f'raw/{path}.gz').read_bytes()))

def check(ok,why):
    if not ok:
        raise ValueError(why)
