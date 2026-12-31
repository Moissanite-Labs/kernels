"""Zero-shot routing uses only text and proposed names. No learned gate input."""
from design48 import *
from prompts55 import *
from ledger48 import decode,bits
import math
HYB,ONLY,VER='HYBRID-55','PROMPT-ONLY-CASCADE','PROMPT-VERIFIED-CASCADE'
ARMS=[HYB,ONLY,VER]
def operand(p):
    return p[:4] if not p[2] or bits(p[4])>=0 else [0]*4
def anonymize(text,op):
    alias={decode(op[0]):'Alice',decode(op[2]):'Bob'}
    return re.sub('[A-Za-z]+',lambda m:alias.get(m[0],m[0]),text)
def difference(p):return p[0]-p[1]
def score(arm,z):
    if arm==ONLY:return difference(z[0]),difference(z[1]) if z[1] else None
    check(arm==VER,'semantic arm')
    a,n,r=z
    return max(a,r)+math.log1p(math.exp(-abs(a-r)))-n,a-r
def decide(f,t,w):
    if f<w[0]:return 1
    return 0 if t>=w[1] else 2
def semantic(enc,texts,arm,w=None):
    # Batch-identical prompts may share a forward in the offline grid.
    if arm==VER:return enc.score([VERIFY.format(clause=s) for s in texts],'ANR')
    check(arm==ONLY,'arm')
    p=enc.score([FACT.format(clause=s) for s in texts],'AN')
    ix=[i for i,v in enumerate(p) if w is None or difference(v)>=w[0]]
    t=enc.score([TIME.format(clause=texts[i]) for i in ix],'AR')
    ts=dict(zip(ix,t,strict=True))
    return [[v,ts.get(i)] for i,v in enumerate(p)]
def hybrid_w(seed):
    return obj('inputs/LOCK.json')['choices']['instruct'+str(seed)]['NP-CASCADE-HYBRID']['w']
def hybrid_scores(z,w):
    h,f,u,t=z
    return difference(h)+w['mix_f']*difference(f),difference(t)+w['mix_t']*difference(u) if t else None
