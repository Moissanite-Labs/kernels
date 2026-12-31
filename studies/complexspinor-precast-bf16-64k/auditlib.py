"""Portable provenance, arrays and integer power integration. No numerical libraries."""
import ast
import bisect
import csv
from decimal import Decimal as D, getcontext
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import zipfile
from types import SimpleNamespace
import prose

getcontext().prec=48
SEAL="82d24569311103d126368043d83bd7e5dd6ab301dc2cf44a9c914858b9bb8b98"
SEEDS=[24017,24043,24089]
BATCHES=[1,8,32,64,128]
MODES=["nl5","nl4","window","matched","isolated","combined","bare","local"]
DEPLOY='C+G-NL5'
ARMS=['A','C',DEPLOY]
TRAIN=['A','C','C-selckpt']
LENGTHS=[(4096,4000),(8192,8000),(2048,1952)]
HOME=b'/'+b'home'+b'/'
MIB=2**20


class Invalid(ValueError):
    pass


def check(ok,reason):
    if not ok:
        raise Invalid(reason)


class DiscreteRandom(random.Random):
    """Replay the generator's uniform choices from the exact underlying 53 random bits."""
    def choices(self,population,*,k):
        out=[]
        for _ in range(k):
            word=((self.getrandbits(32)>>5)<<26)+(self.getrandbits(32)>>6)
            out.append(population[(word*len(population))>>53])
        return out

    def random(self):
        raise Invalid('binary real draw in audit')

    def _randbelow(self,n):
        # Explicit integer sampling also prevents fallback to random() in inherited helpers.
        count=n.bit_length()
        while True:
            value=self.getrandbits(count)
            if value<n:
                return value


# Only the replay process substitutes the integer sampler. Both input digests
# must match the untouched generator used at preflight and during measurement.
prose.random=SimpleNamespace(Random=DiscreteRandom)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def match(data,digest,why):
    check(sha(data)==digest,why)


def pin(path):
    return sha(Path(path).read_bytes())


def invalid_constant(s):
    raise Invalid(s)


def read(path):
    return json.loads(Path(path).read_bytes(),parse_float=D,parse_constant=invalid_constant)


def seal(plan,receipt):
    match(plan,SEAL,'plan pin')
    check(receipt==(SEAL+'  PREREGISTRATION.json\n').encode(),'seal')


def shapes(mode):
    check(mode in MODES,'unknown router')
    shapes={'W_mem.weight':(24,256)}
    if mode not in ('nl4','window'):
        return {**shapes,'local.weight':(40,120),'local.bias':(40,),
             'refine.weight':(40,200),'refine.bias':(40,),'pointer.weight':(6,40),'pointer.bias':(6,),
             'event.0.weight':(32,9),'event.0.bias':(32,),'event.2.weight':(3,32),'event.2.bias':(3,)}
    if mode=='window':
        shapes.update({'norm.weight':(24,), 'norm.bias':(24,)})
    shapes.update({'pointer.0.weight':(128,72 if mode=='window' else 120),'pointer.0.bias':(128,),
                   'pointer.2.weight':(6,128),'pointer.2.bias':(6,)})
    shapes.update({'event.0.weight':(32,9),'event.0.bias':(32,),'event.2.weight':(3,32),'event.2.bias':(3,)})
    return shapes


def checkpoint(path,file_sha,expected):
    check(pin(path)==file_sha,'checkpoint sha')
    hs={k:hashlib.sha256() for k in expected}
    counts=dict.fromkeys(hs,0)
    inventory={k:{} for k in expected}
    with zipfile.ZipFile(path) as f:
        check(len(set(f.namelist()))==len(f.namelist()),'duplicate arrays')
        for name in f.namelist():
            key=name.partition('/')[0] if '/' in name else 'core'
            b=f.read(name)
            check(b[:8]==b'\x93NUMPY\x01\x00' and key in hs,'array')
            offset=10+int.from_bytes(b[8:10],'little')
            header=ast.literal_eval(b[10:offset].decode().strip())
            n=math.prod(header['shape'])
            inventory[key][name.rpartition('/')[2].removesuffix('.npy')]=header['shape']
            check(header['descr']=='<f4' and not header['fortran_order'] and len(b)-offset==4*n,'float32')
            hs[key].update(b[offset:])
            counts[key]+=n
    for key,info in expected.items():
        if key=='core' and info['params']==19689:
            check(inventory[key]==shapes('nl5'),'cal shape')
        if key!='core':
            check(inventory[key]==shapes(key),'head shape')
        check(hs[key].hexdigest()==info['final'] and counts[key]==info['params'],'parameter digest')


def integrate(points):
    return sum((v[0]-u[0])*(u[1]+v[1]) for u,v in zip(points,points[1:]))


def stats(ns,area,tokens):
    check(all(type(x) is int and x>0 for x in [ns,area,tokens]),'integer energy inputs')
    sec=D(ns)/10**9
    joules=D(area)/(2*10**12)
    return dict(tokens=tokens,ns=ns,twice_mw_ns=area,seconds=sec,joules=joules,
                nvml_avg_power_w=joules/sec,energy_j_per_tok=joules/tokens,
                energy_tok_per_j=tokens/joules,energy_wh_run=joules/3600,tok_s=tokens/sec)


def meter(m,trace,times,n,serving):
    spans=m['intervals']
    check(len(spans)>0 and (serving or len(spans)==1),'span count')
    check(m['tokens']==len(spans)*n,'token count')
    ns=area=samples=0
    prev=times[0]
    for a,b in spans:
        check(prev<=a[0]<b[0]<=times[-1] and min(a[1:]+b[1:])>0,'endpoints')
        prev=b[0]
        pts=[a]+trace[bisect.bisect_right(times,a[0]):bisect.bisect_left(times,b[0])]+[b]
        ns+=b[0]-a[0]
        area+=integrate(pts)
        samples+=len(pts)
    check(not serving or ns>=10**9,'replay duration')
    calc=stats(ns,area,n*len(spans))
    check(samples==m['samples'],'poll count')
    for k,v in calc.items():
        if k not in ('tok_s','ns','twice_mw_ns','tokens'):
            check(abs(m[k]-v)<=v*D('1e-13'),'telemetry '+k)
    return dict(samples=samples,**calc)


import base64
from collections import Counter
from decimal import Decimal as D
import random
import re
import struct
import zlib
import prose
import lengths
def phase(r,aug):
    n=r['generated']
    b=zlib.decompress(base64.b64decode(r['rollout'],validate=True))
    check(0<n<=4095 and (n==4095 or n%256==0) and len(b)==n*256,'phase shape')
    exact=0
    for i in range(256):
        a=i//8
        step=1+2*(i%8)
        period=bytes((a+step*j)%32 for j in range(2,34))
        exact+=int(b[i*n:i*n+n]==(period*128)[:n])
    check(exact==r['exact'] and (not exact or n==4095) and
          r['aug']==(exact if aug else None),'exact trajectory')
    return exact


def events(text,trace):
    """Trace format is sparse non-none decisions, with end byte and non-other role pointers."""
    out=[]
    prev=-1
    for j,action,pointers in trace:
        check(prev<j<len(text) and text[j] in b'.?!\n' and action in (1,2),'action clock')
        prev=j
        roles=[[],[],[]]
        last=max(0,j-95)
        if pointers and j-pointers[0][0]>47:
            start=max(last,*(text.rfind(bytes([c]),last,j)+1 for c in b'.?!\n'))
            if start and text[start-1:start].isalpha():
                while start<j and text[start:start+1].isalpha():
                    start+=1
            words=list(re.finditer(rb'[A-Za-z]+',text[start:j]))
            if len(words)>24:
                last=start+words[-24].start()
        for a,n,tag in pointers:
            w=text[a:a+n]
            check(last<=a<a+n<=j and w.isalpha() and not text[a+n:a+n+1].isalpha()
                  and (a==0 or not text[a-1:a].isalpha()) and 1<=tag<=5,'word pointer')
            if not any(roles):
                check(not any(c in text[a:j] for c in b'.?!\n'),'cross-boundary')
            if tag<=2:
                roles[tag-1].append(w.decode('ascii'))
            else:
                roles[2].append(tag-3)
            last=a+n
        src,dst,rel=roles
        if len(src)!=1 or any(len(w)>7 for w in src+dst):
            continue
        if action==1 and len(dst)==len(rel)==1:
            out.append([j,src[0],rel,dst[0]])
        elif action==2 and not dst and 1<=len(rel)<=3:
            out.append([j,src[0],rel[::-1],''])
    return out


def replay(ev,first=False,shuffle=None):
    # List-indexed insertion order and a separate value vector, independent of memory.Table.
    keys=[]
    values=[]
    reads={}
    for pos,x,chain,y in ev:
        if y:
            key=(x,chain[0])
            if key in keys:
                if not first:
                    values[keys.index(key)]=y
            else:
                if len(keys)==32:
                    keys.pop(0)
                    values.pop(0)
                keys.append(key)
                values.append(y)
        else:
            vals=values.copy()
            if shuffle is not None:
                random.Random(shuffle+pos).shuffle(vals)
            for r in chain:
                if (x,r) not in keys:
                    break
                x=vals[keys.index((x,r))]
            else:
                reads[pos]=x
    return reads


def validate_detector(text,trace,claimed):
    check(events(text,trace)==claimed,'detector to graph')


def cut(c,raw,gold,i):
    x=raw+b' A sunny day followed.'
    pos=[len(raw)-1,gold[0][0],len(raw)//2,len(raw)-1][i%4]
    y=x[:pos+1]+bytes(32+(v-32+31)%95 for v in x[pos+1:])
    check((pos,len(x),sha(x),sha(y),len(x)-pos-1)==
          (c['cut'],c['size'],c['original'],c['changed'],c['diff']),'suffix change')
    excerpt={}
    exact=True
    for k in ['dense','graph']:
        u,v=c[k]['hashes']
        diff=c[k]['max_abs']
        check(len(bytes.fromhex(u))==len(bytes.fromhex(v))==32 and diff>=0,'logit evidence')
        exact=exact and u==v and diff==0
        excerpt.update({k+'_sha':u,k+'_alt_sha':v,k+'_max_abs':diff})
    check(bool(exact)==exact_cut(c),"cut replay")
    return dict(index=i,cut=pos,changed=c['diff'],hit=int(c['hit']),exact=int(exact),**excerpt)



def packed(label):
    return json.loads(gzip.decompress(Path('raw/'+str(label)+'.gz').read_bytes()),
                      parse_float=D,parse_constant=invalid_constant)

def wins(g,a):
    return int(g['peak']<a['peak'] and g['ns']*a['tokens']<a['ns']*g['tokens']
               and g['twice_mw_ns']*a['tokens']<a['twice_mw_ns']*g['tokens'])

def power(label,serving,tables):
    data=read('raw/'+label+'.power.json')
    trace=data['trace']
    times=[t for t,_,_ in trace]
    check(len(trace)>2 and all(0<a<b for a,b in zip(times,times[1:])) and
          all(0<w<300000 and 0<mem<7200*MIB for t,w,mem in trace),'NVML trace')
    tables['WORKER_ENERGY'].append(dict(label=label,ns=times[-1]-times[0],
        samples=len(trace),peak_board=max(m for t,w,m in trace),joules=D(integrate(trace))/(2*10**12)))
    return {k:meter(v,trace,times,32*int(k.split('/')[1]) if serving else 128*8192,serving)
            for k,v in data['meters'].items()}

def bind_target(gold,t,target):
    check(replay(gold).get(t-1)==target,'answer binding')

def loss_pair(a,b):
    check(len(a)==len(b)==128 and a==b,'paired losses')

def probe_count(actual,bulk,count):
    check(differences_for_probe(actual,bulk)==count,'probe comparison')

def differences_for_probe(actual,bulk):
    check(len(actual)==len(bulk),'length')
    if not actual==bulk:
        return sum(a!=b for a,b in zip(actual,bulk))
    return 0

def exact_cut(record):
    return all(record[k]['max_abs']==0 and record[k]['hashes'][0]==record[k]['hashes'][1]
               for k in ('dense','graph'))
