"""Optional little-endian, CPU-only interoperability test of Weft's own codec."""
from pathlib import Path
import hashlib
import runpy
import subprocess
import sys
import numpy as np

path=Path(sys.argv[1])
if sys.byteorder!='little':
    raise ValueError('native little-endian fixture required')
codec=runpy.run_path(str(path))
rng=np.random.default_rng(44)
cases=[]
for i in range(512):
    a=rng.integers(-32768,32768,size=(4,4),dtype=np.int32)
    b=rng.normal(size=(4,4))
    b[:,i%4]=0
    raw,deq=codec['quantize_int4'](b,axis=0)
    scales=np.frombuffer(raw,dtype='<f4',count=4).astype(np.float64)
    cases.append((a.tobytes()+raw,scales,a@deq))
data=subprocess.check_output([sys.argv[2]],input=b''.join(t for t,s,y in cases))
blocks=np.frombuffer(data,dtype='<i8').reshape((len(cases),4,4))
for block,(_,s,y) in zip(blocks,cases):
    if not np.array_equal(block*s,y):
        raise ValueError('Weft mismatch')
print('quant.py',hashlib.sha256(path.read_bytes()).hexdigest(),'axis=0 blocks',len(cases),'exact')
