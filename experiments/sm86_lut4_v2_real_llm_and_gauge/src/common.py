import ctypes as c
import json, os
from pathlib import Path
import numpy as np
import torch
from books import levels, signs, panels, NF4

R=Path('results')
P=c.c_void_p
S=c.c_size_t
def check(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def write(name,data):
    (R/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def read(name):
    return json.loads((R/name).read_text())

class Args(c.Structure):
    _fields_=[(n,P) for n in 'codes meta x sign table planes y'.split()]+[('n',S),('k',S)]

def library(path='./build/project.so'):
    lib=c.CDLL(path)
    lib.launch.argtypes=[Args,S,S,P]
    lib.dense.argtypes=[P,Args,S,P]
    return lib

def book(kind):
    if kind=='uniform':
        return np.arange(-7,9,dtype='f')
    if kind=='nf4':
        return NF4.astype('f')
    return np.r_[levels(4),panels(4).astype('e').ravel()].astype('f')

def device(x):
    return torch.as_tensor(x,device='cuda')
