"""Fixed, headerless payload layout for the pinned SmolLM2 checkpoint."""
import ctypes as ct
import functools
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = Path.home()/'.cache/huggingface/w3i'
MODEL = CACHE/'model.safetensors'
RESULTS = ROOT/'results'
SHA = '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'
SHAPES = dict(q=(576,576), k=(192,576), v=(192,576), o=(576,576),
              gate=(1536,576), up=(1536,576), down=(576,1536))
COO = np.dtype([('pos','<u4'),('value','<f4')])
def check(cond, msg):
    if not cond:
        raise ValueError(msg)

check(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sys.flags.isolated and
      sys.dont_write_bytecode, 'use CUDA_VISIBLE_DEVICES="" and -I -B')

def rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    check(peak < 819200, 'RSS exceeded')
    return peak

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def writejson(path, info):
    path.write_text(json.dumps(info, sort_keys=True, indent=2, allow_nan=False)+'\n')

with MODEL.open('rb') as f:
    HEADER = json.loads(f.read(struct.unpack('<Q',f.read(8))[0]))
    OFFSET = f.tell()

def weight(key):
    h = HEADER[key]
    check(h['dtype']=='BF16', key)
    with MODEL.open('rb') as f:
        f.seek(OFFSET+h['data_offsets'][0])
        w = np.fromfile(f,'<u2', np.prod(h['shape'])).reshape(h['shape']).astype('<u4')
    w <<= 16
    return w.view('<f4')

def original(layer, name):
    group = 'self_attn' if name in ('q','k','v','o') else 'mlp'
    return weight(f'model.layers.{layer}.{group}.{name}_proj.weight')

def layout(method, name):
    m,k = SHAPES[name]
    method = method.split('_')[0]
    if method=='q2k':
        return m, 84*((k+255)//256), 0, 0
    if method.startswith('e'):
        stride = int(method[1:3])*k//64
        ne = m*k*86//100000 if method=='e15w' else m*(stride+4)*86//800000
        if method.endswith(('base','zero')):
            ne = 0
    else:
        check(method.startswith(('int2','trit')),method)
        stride = k//4 if method.startswith('int2') else (k+4)//5
        ne = 0
    return m,stride,m,ne

def matrix_bytes(method, name):
    m,s,r,c = layout(method,name)
    return m*s + 4*r + 8*c

def path(method):
    return CACHE/(method+'.bin')

def projection(method,layer,name):
    sizes = {n:matrix_bytes(method,n) for n in SHAPES}
    m,s,r,c = layout(method,name)
    with path(method).open('rb') as f:
        f.seek(layer*sum(sizes.values())+sum(list(sizes.values())[:list(SHAPES).index(name)]))
        data = np.fromfile(f,'u1',m*s).reshape(m,s)
        scales = np.fromfile(f,'<f4',r)
        coo = np.fromfile(f,COO,c)
    check(scales.size==r and coo.size==c, 'short read')
    return data,scales,coo

@functools.cache
def lib():
    dll=ct.CDLL(str(ROOT/'build/fit.so'))
    check(dll.init_book()==1, 'book init')
    return dll

def ptr(x):
    check(x.flags.c_contiguous,'noncontiguous')
    return ct.c_void_p(x.ctypes.data)

@functools.cache
def book():
    y = np.empty((31361,8),'i1')
    lib().get_book(ptr(y))
    return y
