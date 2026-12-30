"""Independent CPU paths for event classification, typed traversal and paired trials.

Self-contained on CPU. The detector replay rebuilds each trigger from
detectors.json and checks its provenance pins against the deterministic
short-prompt generator. The Wiki replay recomputes trigger events, counts
and graph overrides from the shipped masked byte classes. The retrieval
replay regenerates the long held-out prompts from their seeds and
recomputes the confusion matrix, trigger precision and recall, the
scrambled-edge null and the independent graph targets. Raw worker outputs,
model weights and raw logit digests are not part of this bundle.
"""
from pathlib import Path
import json
import random
import numpy as np
import prompts
import stimuli

class Invalid(ValueError):
    pass

def need(ok,why):
    if not ok:
        raise Invalid(why)

def equal(a,b,why):
    need(a==b,why)

def read(path):
    return json.loads(Path(path).read_text())

def issha(s):
    return isinstance(s,str) and len(s)==64 and set(s)<=set('0123456789abcdef')

class Replay:
    def __init__(self,seed):
        spec=read('detectors.json')[str(seed)]
        x,_,lab=prompts.short(seed,1024)
        equal([spec['train'],spec['labels'],spec['steps']],[stimuli.pin(x),stimuli.pin(lab),600],'fit provenance')
        self.theta=[np.array(a,dtype=np.float32) for a in spec['weights']]
        equal([a.shape for a in self.theta],[(72,32),(32,),(32,5),(5,)],'MLP geometry')
        self.params=sum(a.size for a in self.theta)
        need(self.params<=min(5000,.003*2240256),'trigger budget')
        need(all(np.all(a==np.rint(a)) for a in self.theta),'quantized')
        self.lut=np.zeros(256,dtype='u1')
        self.lut[33:127]=5
        self.lut[[32,9,10,13]]=4
        self.lut[65:91]=self.lut[97:123]=3
        self.lut[48:58]=2
        self.lut[128:]=1

    def classify(self,x):
        # Independent flattened one-hot affine evaluation, chunked to bound CPU RAM.
        a=np.pad(self.lut[x],((0,0),(11,0)))
        w,b,v,c=self.theta
        y=np.empty_like(x)
        eye=np.eye(6,dtype='f')
        for i in range(0,len(x),4):
            u=np.lib.stride_tricks.sliding_window_view(a[i:i+4],12,axis=-1)
            z=eye[u].reshape(-1,72)
            logits=np.maximum(0,z@w+b)@v+c
            y[i:i+4]=logits.argmax(1).reshape(-1,x.shape[1])
        return y

    def events(self,row,e,rng=None):
        # Keep a FIFO list. Rebuild the current dictionary from scratch at each read.
        positions=np.flatnonzero(e)
        idx=np.flatnonzero((row>=128)|((row>=48)&(row<=57)))
        fields=np.r_[np.zeros(4,dtype='u1'),row[idx]]
        active=[]
        answer={}
        for pos,n in zip(positions,np.searchsorted(idx,positions,side='right')):
            command=int(e[pos])
            if command==1:
                active.append(fields[n+1:n+4].tolist())
                active=active[-128:]
                continue
            dest=[v for _,_,v in active]
            if rng is not None:
                rng.shuffle(dest)
            graph={(key,edge):v for (key,edge,_),v in zip(active,dest)}
            key,*edges=fields[n+4-command:n+4].tolist()
            for edge in edges:
                key=graph.get((key,edge))
                if key is None:
                    break
            if key is not None:
                answer[int(pos)]=key
        return answer

def identical(checks):
    return all(c['max_error']==0 and c['max_error']<1e-6 and
               all(c[k][0]==c[k][1] for k in ('events','dense','augmented','routes')) for c in checks)

def wiki_replay(seed,det,row,test=None):
    """Recompute one seed's Wiki trigger events, counts and graph overrides.

    Runs the independent classifier over the shipped masked byte classes and
    compares the recomputed write, query and override totals with the
    recorded WIKITEXT.csv row. Every override value must be copied from a
    prior operand byte in the same window, which the masked classes preserve.
    """
    if test is None:
        with np.load('WIKI_CLASSES.npz') as f:
            test=f[str(seed)]
    e=det.classify(test[:,:-1])
    counts=np.bincount(e.ravel(),minlength=5).tolist()
    hits=[[i,t,v] for i,(w,ev) in enumerate(zip(test,e)) for t,v in det.events(w,ev).items()]
    for i,t,v in hits:
        w=test[i]
        idx=np.flatnonzero((w>=128)|((w>=48)&(w<=57)))
        need(v in set(int(x) for x in w[idx[idx<=t]]),'override copy provenance')
    equal(row['writes'],counts[1],'wiki writes replay')
    equal(row['queries'],sum(counts[2:]),'wiki queries replay')
    equal(row['hits'],len(hits),'wiki overrides replay')
    return dict(events=stimuli.pin(e),counts=counts,hits=hits)

def retrieval_replay(seed,det,plan,row):
    """Regenerate one held-out cell and recompute its graph evidence.

    Rebuilds the long prompts from the seed, reruns the independent
    classifier, and recomputes the confusion matrix, trigger precision and
    recall, the scrambled-edge null reads and the independent graph targets.
    Every recomputed quantity must equal the recorded RECALL.csv row, and
    the recorded C+G exact count must stay within the bounds implied by the
    recomputed routes (hits answer directly, misses fall back to C).
    """
    t,d,h=row['T'],row['distance'],row['hops']
    n=plan['probes']
    a,b,lab=prompts.long(seed,t,h,d,n)
    need(np.all((a[::2]!=a[1::2]).sum(1)==1) and np.all(b[::2]!=b[1::2]),'paired intervention')
    need(np.all(lab[:,t-d]==1) and np.all(a[:,t-d-1]>=192) and not np.any((a>=128)&(a<192)),'distance and holdout')
    e=det.classify(a)
    mat=np.bincount((lab*5+e).ravel(),minlength=25).reshape(5,5)
    tp=int(np.trace(mat[1:,1:]))
    events=int(mat[:,1:].sum())
    positives=int(mat[1:,:].sum())
    need(events>0 and positives>0,'recall denominators')
    null=hits=correct=0
    for i,(r,ev) in enumerate(zip(a,e)):
        ans=det.events(r,ev).get(t-1,-1)
        if ans>=0:
            hits+=1
            if ans==int(b[i]):
                correct+=1
        rng=random.Random(seed*10**8+t*1000+h*200+i)
        if det.events(r,ev,rng).get(t-1,-1)>=0:
            null+=1
        equal(det.events(r,lab[i])[t-1],int(b[i]),'independent graph target')
    equal(row['events'],events,'recall events replay')
    equal(row['positives'],positives,'recall positives replay')
    equal(row['true_events'],tp,'recall true events replay')
    equal(row['precision'],tp/events,'recall precision replay')
    equal(row['recall'],tp/positives,'recall recall replay')
    equal(row['null_hits'],null,'recall null replay')
    need(correct<=row['C+G']<=correct+(n-hits),'recall C+G route bounds')
    return dict(confusion=mat.tolist(),null=null,hits=hits,correct=correct)
