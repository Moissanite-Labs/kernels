"""Closed inventory with canonical relative paths. Exclude volatile local caches."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import re,os
from pathlib import Path
from storage import check,filehash
from dataio import match

def paths():
    result=[]
    for p in Path('.').rglob('*'):
        if '.cache' in p.parts or '__pycache__' in p.parts: continue
        if str(p) in ('SHA256SUMS','complexspinor_gpu_epistemic_polarity_256k.log'): continue
        check(not p.is_symlink(),'symlink')
        if p.is_file():
            check(re.fullmatch(r'[A-Za-z0-9_./-]+',str(p)) is not None,'inventory filename')
            result.append(str(p))
    return sorted(result)

def inventory():
    return {k:filehash(k) for k in paths()}

def manifest(inv):
    return ''.join(f'{inv[k]}  {k}\n' for k in sorted(inv)).encode()

def verify_manifest(data,inv):
    match(data,manifest(inv),'SHA256SUMS inventory')

def seal(write=False):
    path=Path('SHA256SUMS')
    inv=inventory()
    if write:path.write_bytes(manifest(inv))
    verify_manifest(path.read_bytes(),inv)
    return len(inv)

if __name__=='__main__':
    print(seal(True))
