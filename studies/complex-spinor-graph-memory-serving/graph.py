"""Causal learned event detector and bounded, latest-write-wins graph.
This module never sees the template lists, annotations, targets or a dataset switch.
"""
from collections import deque
import json
from pathlib import Path
import numpy as np

WIDTH=12
CLASSES=6
HIDDEN=32
CAP=128

def category(x):
    if x>=128:
        return 1
    if 48<=x<=57:
        return 2
    if 65<=x<=90 or 97<=x<=122:
        return 3
    if x in (9,10,13,32):
        return 4
    return 5 if 33<=x<127 else 0

LUT=np.array(list(map(category,range(256))),dtype='u1')

def windows(x):
    a=np.pad(LUT[x],((0,0),(WIDTH-1,0)))
    return np.lib.stride_tricks.sliding_window_view(a,WIDTH,axis=1)

class Detector:
    def __init__(self,seed):
        spec=json.loads(Path(__file__).with_name('detectors.json').read_text())[str(seed)]
        self.weights=[np.asarray(v,dtype='f') for v in spec['weights']]
        w,b,v,c=self.weights
        self.table=w.reshape(WIDTH,CLASSES,HIDDEN)
        self.count=sum(x.size for x in self.weights)
        bound=np.max(np.abs(w))*WIDTH+np.max(np.abs(b))
        if bound*np.max(np.abs(v))*HIDDEN+np.max(np.abs(c))>=2**24:
            raise ValueError('integer exactness')
    def predict(self,x):
        # Integer-valued weights allow exact FP32 matmuls (TF32 off).
        w,b,v,c=self.weights
        result=[]
        for chunk in np.array_split(x,max(1,(x.size+65535)//65536)):
            a=windows(chunk)
            y=np.broadcast_to(b,(*a.shape[:-1],HIDDEN)).copy()
            for i in range(WIDTH):
                y+=self.table[i][a[:,:,i]]
            result.append((np.maximum(y,0)@v+c).argmax(-1).astype('u1'))
        return np.concatenate(result)

class Memory:
    def __init__(self):
        self.edges=deque(maxlen=CAP)
    def put(self,t,k,r,v):
        self.edges.append((int(t),int(k),int(r),int(v)))
    def lookup(self,t,k,relations):
        for relation in relations:
            for end,src,rel,val in reversed(self.edges):
                if end<t and (src,rel)==(k,relation):
                    k=val
                    break
            else:
                return -1
        return int(k)
    def scrambled(self,rng):
        other=Memory()
        vals=[v for _,_,_,v in self.edges]
        rng.shuffle(vals)
        for (end,src,rel,_),v in zip(self.edges,vals):
            other.put(end,src,rel,v)
        return other

def apply(row,events,rng=None):
    """Sparse equivalent of updating a four-operand shift register on every byte."""
    mem=Memory()
    hits={}
    operands=np.flatnonzero((LUT[row]==1)|(LUT[row]==2))
    for t in np.flatnonzero(events):
        n=operands.searchsorted(t,side='right')
        tail=[0]*(4-min(4,n))+row[operands[max(0,n-4):n]].tolist()
        event=int(events[t])
        if event==1:
            mem.put(t,*tail[-3:])
        else:
            g=mem if rng is None else mem.scrambled(rng)
            v=g.lookup(t,tail[-event],tail[1-event:])
            if v>=0:
                hits[int(t)]=v
    return mem,hits

def diagnostics():
    m=Memory()
    m.put(2,10,1,11)
    m.put(3,10,2,50)
    m.put(4,10,1,12)
    m.put(5,12,3,13)
    m.put(6,13,4,14)
    result=[m.lookup(2,10,[1]),m.lookup(4,10,[1]),m.lookup(5,10,[1]),
            m.lookup(5,10,[2]),m.lookup(6,10,[1,3,4]),m.lookup(7,10,[1,3,4])]
    for i in range(CAP):
        m.put(7+i,25,2,i)
    return result+[len(m.edges),m.lookup(999,10,[1]),m.lookup(999,25,[2])]
