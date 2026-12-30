"""Independent stdlib action-head calculation on structurally valid writes."""
from functools import lru_cache
import math,struct,zipfile
from design import REF

def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]

@lru_cache(None)
def weights(seed):
    with zipfile.ZipFile(REF/f'router{seed}.npz') as z:
        def array(name,n):
            b=z.read('nl5/event.'+name+'.npy')
            if b[:8]!=b'\x93NUMPY\x01\x00' or b"'<f4'" not in b[:128]: raise ValueError(name)
            return struct.unpack(f'<{n}f',b[10+int.from_bytes(b[8:10],'little'):])
        return array('0.weight',288),array('0.bias',32),array('2.weight',96),array('2.bias',3)

@lru_cache(None)
def margin(seed,r,end):
    a,b,c,d=weights(seed)
    hidden=[]
    for i,x in enumerate(b):
        for j in (0,1,2+r,5+b'.!?\n'.index(end)):
            x=f32(x+a[9*i+j])
        hidden.append(f32(x/f32(1+f32(math.exp(-x)))))
    logits=[]
    for i in range(3):
        y=[f32(x*c[32*i+j]) for j,x in enumerate(hidden)]
        for stride in (16,8,4,2,1):
            y=[f32(y[j]+y[j+stride]) for j in range(stride)]
        logits.append(f32(y[0]+d[i]))
    return f32(logits[1]-max(logits[0],logits[2]))

def score_events(seed,raw,events):
    return [[j,x,c,y,margin(seed,c[0],int(raw[j])) if y else 0] for j,x,c,y in events]
