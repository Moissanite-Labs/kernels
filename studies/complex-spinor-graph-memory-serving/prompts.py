"""Training and held-out multigraph language. Annotations are training labels and audit data only."""
import random
import numpy as np

TRAIN = ([b'set', b'add'], [b'get', b'ask'], [b':',b'/',b'=',b'-'], [b' ',b'\t'])
TEST = ([b'remember', b'points to'], [b'trace from', b'follow'], [b'|',b'~',b'+',b'^'], [b'\n',b'\r'])

def encode(r,parts,query,test):
    verbs,questions,seps,stops = TEST if test else TRAIN
    prefix = r.choice(questions if query else verbs)+b' '
    body = bytes([parts[0]])
    for x in parts[1:]:
        body += r.choice(seps)*r.randint(1,2)+bytes([x])
    return prefix+body+r.choice(stops)

def example(r,t,h,d=0):
    test = bool(d)
    vocab = range(192,256) if test else range(128,192)
    keys = r.sample(vocab,48 if test else 4)
    ends = r.sample([k for k in vocab if k not in keys[:h]],2)
    rels = [r.sample(range(48,56),2) for _ in keys]
    path = [(keys[i],rels[i][0],keys[i+1] if i+1<h else ends[0]) for i in range(h)]
    query = encode(r,[keys[0]]+[row[1] for row in path],True,test)
    required = [encode(r,e,False,test) for e in path]
    distract = [encode(r,[k,l,r.choice(vocab)],False,test)
                for i,k in enumerate(keys) for j,l in enumerate(rels[i]) if i>=h or j]
    r.shuffle(distract)
    body = bytearray(r.choices(b'  abcdefghijklmnopqrstuvwxyz!?.,;  01234567',k=t))
    labels = bytearray(t)
    def paste(a,b,tag):
        body[a:a+len(b)] = b
        labels[a+len(b)-1] = tag
    paste(t-len(query),query,1+h)
    start=0
    if test:
        start=t+1-d-len(required[0])
        paste(start,required[0],1)
        prior=required[1:]
        r.shuffle(prior)
        end=start
        for e in prior:
            end-=len(e)+r.randint(0,4)
            paste(end,e,1)
        start=t+1-d
    else:
        distract+=required
        r.shuffle(distract)
    # Near misses contain operands but no valid termination.
    for _ in range(24 if test else 1):
        decoy=encode(r,[r.choice(vocab),r.randrange(48,56),r.choice(vocab)],False,test)
        distract.append(decoy[:-1]+b'!')
    r.shuffle(distract)
    slack=t-len(query)-sum(map(len,distract))-start
    if slack<0:
        raise ValueError('overlong prompt')
    for offset,e in zip(sorted(r.choices(range(slack+1),k=len(distract))),distract):
        paste(start+offset,e,int(e[-1]!=33))
        start+=len(e)
    if len(body)!=t or labels.count(1)!=(96 if test else 8):
        raise ValueError('record placement')
    changed=None
    if test:
        # Use the annotated source and relation only to locate the counterfactual.
        locs=[i for i,a in enumerate(labels) if a==1]
        ix=next(i for i in locs if body[i+1-len(required[-1]):i+1]==required[-1])
        changed=body.copy()
        changed[ix-1]=ends[1]
    return body,labels,ends,changed

def short(seed,n):
    r=random.Random(seed+260000)
    x,y,labels=[],[],[]
    for i in range(n):
        row,lab,ans,_=example(r,128,i%3+1)
        x.append(row)
        y.append(ans[0])
        labels.append(lab)
    return np.asarray(x,dtype='u1'),np.asarray(y,dtype='u1'),np.asarray(labels,dtype='u1')

def long(seed,t,h,d,n):
    r=random.Random(seed*100000+10*t+h)
    x,y,labels=[],[],[]
    for _ in range(n//2):
        row,lab,ans,changed=example(r,t,h,d)
        x.extend([row,changed])
        y.extend(ans)
        labels.extend([lab,lab])
    return np.asarray(x,dtype='u1'),np.asarray(y,dtype='u1'),np.asarray(labels,dtype='u1')
