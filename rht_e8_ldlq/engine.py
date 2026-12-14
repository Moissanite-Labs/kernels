"""Real matrix and full greedy decode parity, then separate interleaved trials.

The independent oracle follows the scalar arithmetic order of the unrotated baseline
decode.py. No C matvec, packed decoder or FWHT is called by the oracle.
"""
import argparse
import ctypes as ct
import hashlib
import math
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import common as cm
import q2
from rotation import signs

BITS = {'e12zero_r64L':12, 'e15zero_r64L':15, 'int2ws':2, 'q2k':3}
FIXED_SCALE = {'e12zero_r64D':12, 'e15zero_r64D':15}
PROJS = ('q','k','v','o','gate','up','down')
GROUPS = ('q','o','gate','down')
N, D, KV, V, M, T = 30, 576, 192, 49152, 1536, 128
OUTS = 3*D+2*KV+2*M
INPUTS = 3*D+M
P, I, Z = ct.c_void_p, ct.c_int, ct.c_size_t
THREADS = (1,2,4,8)


class Matrix(ct.Structure):
    _fields_ = [('rows',Z), ('cols',Z), ('count',Z), ('bits',ct.c_uint),
                ('data',P), ('scale',P), ('coo',P)]


class Model(ct.Structure):
    _fields_ = [('table',P), ('norm',P), ('trig',P), ('weights',P), ('signs',P)]


class Trace(ct.Structure):
    _fields_ = [('raw',P), ('rotated',P), ('ticks',P), ('step',P)]


def native(lib='engine.so'):
    dll = ct.CDLL(str(cm.ROOT/'build'/lib))
    dll.init_engine.argtypes = [P]
    dll.e8_validate.argtypes = [ct.POINTER(Matrix), Z, Z, Z]
    dll.e8_validate.restype = ct.c_bool
    dll.generate.argtypes = [ct.POINTER(Model), P, I, I, I, P, P, P, P, P, P, I]
    cm.check(dll.init_engine(cm.ptr(cm.book())) == 1, 'VNNI or dictionary check failed')
    return dll


def constants():
    table = np.empty((V,D),'<u4')
    with cm.MODEL.open('rb') as f:
        f.seek(cm.OFFSET+cm.HEADER['model.embed_tokens.weight']['data_offsets'][0])
        for j in range(0,V,256):
            tile=table[j:j+256]
            tile[:]=np.fromfile(f,'<u2',tile.size).reshape(tile.shape)
    table <<= 16
    table=table.view('<f4')
    norm = np.stack([cm.weight(f'model.layers.{l}.{name}.weight') for l in range(N)
                     for name in ['input_layernorm','post_attention_layernorm']]
                    + [cm.weight('model.norm.weight')])
    theta = np.outer(np.arange(T), 100000.**(-np.arange(32)/32))
    trig = np.column_stack((np.cos(theta),np.sin(theta))).astype('<f4')
    cm.check(table.shape==(V,D) and norm.shape==(N*2+1,D), 'checkpoint dimensions')
    return table,norm,trig


def read_model(dll, method, shared, alias=None):
    bits = BITS[method]
    store = {}
    desc = (Matrix*(N*7))()
    total = 0
    for l in range(N):
        for j,name in enumerate(PROJS):
            m,k = cm.SHAPES[name]
            data,scale,coo = cm.projection(method,l,name)
            total += data.nbytes + scale.nbytes + coo.nbytes
            cm.check(not len(coo), 'requires zero escapes')
            if bits==2:
                # INT2 packs the same bytes row-wise in the packed kernel.
                data = np.column_stack((data,scale.view('u1').reshape(m,4)))
            if alias is not None:
                # The D and L fits differ only in scale. Verify and retain
                # one copy of the exact same immutable packed rank bytes.
                ranks = alias.keep[2][l,name][0]
                cm.check(np.array_equal(data,ranks),'D/L ranks')
                data = ranks
            if method.endswith('G'):
                scale=scale.view('<f2').reshape(m,2)
                cm.check(np.array_equal(data,cm.projection(method[:-1]+'D',l,name)[0]),
                         'grouped D rank stream')
            store[l,name] = data,scale
            w = Matrix(m,k,0,bits,cm.ptr(data),cm.ptr(scale),None)
            if bits>=12:
                cm.check(np.isfinite(scale).all() and np.all(scale>0),'nonpositive scale')
                # the packed kernel's rank validator requires tick scales. Substitute
                # ones for this check only, preserving actual FP32 scales.
                dummy = np.ones(m,np.float32)
                w.scale = cm.ptr(dummy)
                cm.check(dll.e8_validate(ct.byref(w),data.nbytes,m,0),(method,l,name))
                w.scale = cm.ptr(scale)
            else:
                stride = k//4+4 if bits==2 else 84*((k+255)//256)
                cm.check(data.shape==(m,stride), ('stride',method,l,name))
            desc[7*l+j] = w
    cm.check(total == cm.path(method).stat().st_size, 'payload length')
    s = np.concatenate([signs(l,n) for l in range(N) for n in GROUPS]).astype('f4')
    cm.check(s.size==N*INPUTS and np.all(abs(s)==1),'sign layout')
    model = Model(*map(cm.ptr,shared),ct.addressof(desc),cm.ptr(s) if bits>=12 else None)
    model.keep = shared, desc, store, s
    return model


def reference_dot(packed, bits, x, l, name, wide=False):
    if bits>=12:
        x = x*signs(l,name).astype('f4')
        for stride in (1,2,4,8,16,32):
            lo,hi = np.split(x.reshape(-1,stride*2),2,axis=1)
            x = np.concatenate([lo+hi,lo-hi],axis=1).reshape(-1)
        end=len(x)//128*128 if wide else 0
        if end:
            lo,hi=np.split(x[:end].reshape(-1,128),2,axis=1)
            x[:end]=np.concatenate([lo+hi,lo-hi],axis=1).reshape(-1)*np.float32(1/math.sqrt(128))
        x[end:]*=np.float32(1/math.sqrt(64))
    peak = float(np.max(np.abs(x)))
    step = peak/127 if peak else 1.
    q = np.rint(x.astype(np.float64)/step).astype(np.int8)
    data, scale = packed
    if bits==3:
        return q2.matvec(data,q),step,q,x
    if bits==2:
        codes = (data[:,:-4,None] >> np.arange(0,8,2,dtype='u1')) & 3
        w = codes.reshape(len(data),len(x)).astype(np.float64)*2-3
    else:
        at = bits*np.arange(len(x)//8, dtype='u4')
        b = np.pad(data,((0,0),(0,2)))
        j = at//8
        window = (b[:,j].astype('u4') + (b[:,j+1].astype('u4')<<8)
                  + (b[:,j+2].astype('u4')<<16))
        ranks = (window >> (at%8)) & ((1<<bits)-1)
        w = cm.book()[ranks].reshape(len(data),len(x)).astype(np.float64)
    if scale.ndim==2:
        groups=w.reshape(len(w),2,-1)*scale[:,:,None]
        return groups.reshape(w.shape) @ (q.astype(np.float64)/32),step,q,x
    return (w*scale[:,None]) @ (q.astype(np.float64)/32),step,q,x


def rms(x, gamma):
    sq = x.astype(np.float64)**2
    inv = 1/math.sqrt(np.cumsum(sq)[-1]/D+1e-5)
    return (x.astype(np.float64)*inv).astype(np.float32)*gamma


def attention(q,k,v,trig,cache):
    def rotate(x):
        a,b = np.split(x.reshape(-1,64),2,axis=1)
        c,s = np.split(trig,2)
        return np.column_stack((a*c-b*s,a*s+b*c))
    cache.append((rotate(k),v.reshape(3,64)))
    keys, vals = [np.repeat(np.stack(z),3,axis=1) for z in zip(*cache)]
    dots = rotate(q).astype(np.float64)[None,:,:] * keys
    score = np.cumsum(dots,axis=2)[:,:,-1]/8
    score -= score.max(axis=0)
    exp = np.array([math.exp(a) for a in score.ravel()]).reshape(score.shape)
    numer = np.cumsum(exp[...,None]*vals,axis=0)[-1]
    denom = np.cumsum(exp,axis=0)[-1]
    return (numer/denom[:,None]).astype(np.float32).ravel()


def head(table,x):
    # Tile to avoid materializing a second copy of the tied FP32 table.
    y = np.empty(V,np.float32)
    for start in range(0,V,1024):
        tile = table[start:start+1024]*x
        lanes = np.cumsum(tile.reshape(-1,D//16,16),axis=1)[:,-1]
        while lanes.shape[-1]>1:
            a,b = np.split(lanes,2,axis=1)
            lanes = a+b
        y[start:start+1024] = lanes[:,0]
    return y


def arrays(n):
    return dict(raw=np.empty((n,N,OUTS),'f8'), rotated=np.empty((n,N,INPUTS),'f4'),
                ticks=np.empty((n,N,INPUTS),'i1'), step=np.empty((n,N,4),'f8'))


def reference(method, model, prompt, steps):
    (table,norm,trig),_,store,_ = model.keep
    cache = [[] for _ in range(N)]
    trace = arrays(steps)
    logits = np.empty((steps,V),np.float32)
    ids = np.empty(steps,np.int32)
    for t in range(steps):
        h = table[prompt[t] if t<len(prompt) else ids[t-1]].copy()
        for l in range(N):
            off = col = 0
            def project(name,x):
                nonlocal off,col
                dot,step,q,r = reference_dot(store[l,name],BITS[method],x,l,name,'128' in method)
                if name in GROUPS:
                    trace['step'][t,l,GROUPS.index(name)] = step
                    trace['ticks'][t,l,col:col+len(q)] = q
                    trace['rotated'][t,l,col:col+len(r)] = r
                    col += len(q)
                trace['raw'][t,l,off:off+len(dot)] = dot
                off += len(dot)
                return (dot*(step*32 if BITS[method]==3 else step)).astype(np.float32)
            x = rms(h,norm[l*2])
            a = attention(*(project(n,x) for n in ('q','k','v')),trig[t],cache[l])
            h += project('o',a)
            x = rms(h,norm[l*2+1])
            gate = project('gate',x).astype(np.float64)
            up = project('up',x)
            silu = gate/(1+np.exp(np.minimum(-gate,709.0)))
            h += project('down',silu.astype(np.float32)*up)
            cm.check((off,col)==(OUTS,INPUTS),'trace size')
        logits[t] = head(table,rms(h,norm[-1]))
        ids[t] = np.argmax(logits[t])
    return dict(**trace,logits=logits,ids=ids)


def digest(a):
    return hashlib.sha256(a).hexdigest()


def identical(a,b,context):
    cm.check(a.shape==b.shape and a.dtype==b.dtype,context)
    ty = 'u%d'%a.itemsize
    bad = a.view(ty)!=b.view(ty)
    if bad.any():
        i = tuple(int(z) for z in np.argwhere(bad)[0])
        raise ArithmeticError(f'{context}: {bad.sum()} mismatches, first {i}, {a[i]} vs {b[i]}')
    cm.check(np.isfinite(a).all(), ('nonfinite',context))


def run(dll,model,prompt,nth,n,traced=False,fixed=False):
    cm.check(len(prompt)<=n<=T,'decode length')
    ids = np.empty(n,np.int32)
    logits = np.empty((n,V),np.float32)
    tr = arrays(n) if traced else {}
    trace = Trace(*map(cm.ptr,tr.values())) if traced else None
    times = np.empty((n,2),np.uint64)
    stats = np.zeros(1+nth,np.uint64)
    cache = np.empty((N,2,T,KV),np.float32)
    ok = dll.generate(ct.byref(model),cm.ptr(prompt),len(prompt),n,nth,cm.ptr(cache),
                      cm.ptr(logits),cm.ptr(ids),ct.byref(trace) if traced else None,
                      cm.ptr(times),cm.ptr(stats),int(fixed))
    cm.check(ok==1,('native error',nth))
    cm.check(int(sum(map(int,stats[1:])))-int(stats[0])==n*2892,'tile accounting')
    return dict(**tr,logits=logits,ids=ids),times,stats


def parity(dll,shared,method,prompt):
    model=read_model(dll,method,shared)
    steps=len(prompt)+1
    expected=reference(method,model,prompt,steps)
    for nth in (1,8):
        actual,_,_=run(dll,model,prompt,nth,steps,True)
        for name in expected:
            identical(actual[name],expected[name],(method,nth,name))
    return dict(steps=steps,threads=[1,8],projections=N*7,
                prefix2_sha256=digest(expected["logits"][:2]),
                compared_per_thread={k:v.size for k,v in expected.items()},
                hashes={k:digest(v) for k,v in expected.items()},
                mismatches=0,max_ulp=0,sha256=cm.sha(cm.path(method)))


def summary(ns):
    ms=ns/1e6
    def q(a):
        lo,med,hi=np.percentile(a,[25,50,75])
        return dict(median=med,q1=lo,q3=hi,iqr=hi-lo)
    return dict(ms_per_token=q(ms),tokens_per_second=q(1000/ms))


def benchmark(dll,shared,prompt,repeat,tokens):
    n=len(prompt)+tokens
    models={}
    for m in BITS:
        alias=models[m[:-1]+'L'] if m in FIXED_SCALE else None
        models[m]=read_model(dll,m,shared,alias)
    # The full trial must reproduce a single-threaded replay exactly.
    gold={m:run(dll,model,prompt,1,n)[0] for m,model in models.items()}
    methods={m:dict(sha256=cm.sha(cm.path(m)),ids=gold[m]['ids'].tolist(),
                    full_logits_sha256=digest(gold[m]['logits']),prefix3_sha256=digest(gold[m]['logits'][:3]),
                    threads={str(t):dict(ns=[],rescue_and_worker_tiles=[]) for t in THREADS})
             for m in models}
    rng=np.random.default_rng(20261211)
    schedule=[(m,t,False) for m in BITS for t in THREADS]
    for m,b in BITS.items():
        if b>=12 and not m.endswith('G'):
            schedule.append((m,8,True))
            methods[m]['static8']=dict(ns=[],rescue_and_worker_tiles=[])
    rounds=[]
    for rep in range(-1,repeat):
        order=[schedule[i] for i in rng.permutation(len(schedule))]
        rounds.append(dict(order=order,load=os.getloadavg()))
        for m,t,fixed in order:
            actual,times,stats=run(dll,models[m],prompt,t,n,fixed=fixed)
            for name in gold[m]:
                identical(actual[name],gold[m][name],(m,t,rep,name))
            if rep>=0:
                row=methods[m]['static8'] if fixed else methods[m]['threads'][str(t)]
                row['ns'].append(times[len(prompt):].sum(axis=0).tolist())
                row['rescue_and_worker_tiles'].append(stats.tolist())
        print('Timing round',rep+1,'RSS KiB',cm.rss(),flush=True)
    for m in methods:
        rows=dict(methods[m]['threads'])
        if 'static8' in methods[m]:
            rows['static8']=methods[m]['static8']
        for t,row in rows.items():
            for name,vals in zip(('linear','full'),np.array(row['ns']).T):
                row[name]=summary(vals/tokens)
            print(m,t,*[round(row[k]['tokens_per_second']['median'],2)
                        for k in ('linear','full')],flush=True)
    return dict(measured_tokens=tokens,measured_trials=repeat,warmup_trials=1,
                rounds=rounds,seed=20261211,load_end=os.getloadavg(),methods=methods)


def prompt_ids():
    ids=np.load(cm.CACHE/'eval.npy').astype('<i4')
    cm.check(digest(ids)=='1d570a1d9282cf0dcdd8729222353ccca7db3cd50389da054d6b780f0870fc97',
             'test token hash')
    return ids[0,:2].copy()


def main():
    p=argparse.ArgumentParser()
    task=p.add_mutually_exclusive_group(required=True)
    task.add_argument('--check',action='store_true')
    task.add_argument('--sanitize',action='store_true')
    task.add_argument('--time',action='store_true')
    p.add_argument('--loaded',action='store_true',help='time concurrently with study jobs, also check fixed-scale D')
    p.add_argument('--repeat',type=int,default=7)
    p.add_argument('--tokens',type=int,default=12)
    args=p.parse_args()
    cm.check(cm.sha(cm.MODEL)==cm.SHA,'checkpoint hash')
    prompt=prompt_ids()
    shared=constants()
    dll=native('engine_san.so' if args.sanitize else 'engine.so')
    if args.loaded:
        BITS.update(FIXED_SCALE)
    if args.time:
        cm.check(args.repeat>0 and 0<args.tokens<T-1,'invalid trial')
        result=benchmark(dll,shared,prompt,args.repeat,args.tokens)
        file='engine_loaded.json' if args.loaded else 'engine_time.json'
    else:
        result=dict(methods={},asan_ubsan=args.sanitize)
        for m in (FIXED_SCALE if args.loaded else BITS):
            result['methods'][m]=parity(dll,shared,m,prompt)
            print(m,'1T/8T parity exact',flush=True)
        stem='engine_d' if args.loaded else 'engine'
        file=stem+('_san.json' if args.sanitize else '.json')
    result.update(checkpoint_sha256=cm.SHA,prompt=prompt.tolist(),rss_kib=cm.rss())
    cm.writejson(cm.RESULTS/file,result)


if __name__=='__main__':
    main()
