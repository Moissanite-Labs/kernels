"""Prompt construction only. No imports from this file on the inference path."""
import gzip
import hashlib
from pathlib import Path
import random
import re
import prose

REF=Path('../prior_precast_pareto_64k/inputs')
SEEDS=(24017,24043,24089)
BATCHES=(1,8,32,64,128)
TASKS=('one','two','three','four','overwrite','passive')
PAIRS=32
LONG=(16384,32768,65536,131072,262144)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def split(plan,k):
    raw=gzip.decompress((REF/(k+'.utf8.gz')).read_bytes())
    pins=plan['expected_corpus']['corpus']
    prose.check(set(pins)=={'train','validation','test'} and len(set(pins.values()))==3 and
                sha(raw)==pins[k],'split identity')
    return raw

def names(plan):
    forbidden=set(x.lower() for x in prose.TRAIN+prose.TEST)
    for k in ('train','test','validation'):
        forbidden.update(x.decode().lower() for x in re.findall(b'[a-zA-Z]+',split(plan,k)))
    for seed in SEEDS:
        rng=random.Random(seed+870000)
        dev=[]
        while len(dev)<96:
            word=''.join(rng.choice('bcdfghjklmnprstvwz' if j%2==0 else 'aeiou') for j in range(rng.choice([4,4,5,5,6,7]))).title()
            if word not in dev+prose.TRAIN+prose.TEST:
                dev.append(word)
        forbidden.update(s.lower() for s in dev)
    rng=random.Random(380024)
    vocab=[]
    for length in (4,5,6,7):
        while sum(len(s)==length for s in vocab)<16:
            w=''.join(rng.choice('bcdfghjklmnprstvwz' if j%2==0 else 'aeiou') for j in range(length))
            if w not in forbidden:
                vocab.append(w.title())
                forbidden.add(w)
    return vocab

def generate(seed,t,suite,p,vocab,grammar=1,count=PAIRS):
    rng=random.Random(10**6*seed+10*t+TASKS.index(suite))
    d=t-192
    for pair in range(count):
        h=[1,2,3,4,1,1+pair%2][TASKS.index(suite)]
        people=rng.sample(vocab,5)
        chain=rng.choices(range(3),k=h)
        x,y=people[0],people[h]
        other=rng.choice([w for w in vocab if len(w)==len(y) and w not in people])
        unused=[w for w in vocab if w not in people+[other]]
        rng.shuffle(unused)
        edges=[(people[i],r,people[i+1]) for i,r in enumerate(chain)]
        if suite=='overwrite':
            edges.insert(0,(x,chain[0],people[4]))
        decisive=len(edges)-1
        edges.append((x,(chain[0]+1)%3,unused.pop()))
        while len(edges)<16:
            edges.append((unused.pop(),rng.randrange(3),unused.pop()))
        order=list(range(1,16))
        rng.shuffle(order)
        order.insert(0,0)
        q=prose.query(rng,grammar,x,chain)
        prefix=''
        gold=[]
        for j,i in enumerate(order):
            a,r,b=edges[i]
            reverse=False
            if suite=='passive':
                reverse=(h==1 or (pair//2)%3 in (i,2)) if i<h else bool(rng.randrange(2))
            s=prose.fact(rng,grammar,a,r,b,reverse)
            end=t-d if not j else t-d+j*(d-len(q)-1)//16+rng.randint(-35,35)
            prefix+=prose.filler(rng,p,end-len(s)-len(prefix))
            if i==decisive:
                offset=len(prefix)+prose.offset_of(s,b)
            prefix+=s+' '
            gold.append([len(prefix)-2,a,[r],b])
        prefix+=prose.filler(rng,p,t-len(q)-len(prefix))+q
        gold.append([t-1,x,chain,''])
        prose.check(len(prefix)==t and gold[0][0]==191,'prompt')
        for target in [y,other]:
            text=prose.substitute(prefix,offset,y,target)
            labels=[row.copy() for row in gold]
            labels[order.index(decisive)][3]=target
            yield text.encode(),dict(gold=labels,target=target,pin=sha(text.encode()))
