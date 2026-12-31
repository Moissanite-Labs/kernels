"""Separate deterministic development corpora. No calls to the test generator."""
import random
import prose
from design import split,sha
def devnames(seed):
    rng=random.Random(seed+870000)
    dev=[]
    while len(dev)<96:
        word=''.join(rng.choice('bcdfghjklmnprstvwz' if j%2==0 else 'aeiou') for j in range(rng.choice([4,4,5,5,6,7]))).title()
        if word not in dev+prose.TRAIN+prose.TEST:
            dev.append(word)
    return dev

def pools(plan):
    a,b=[prose.pool(split(plan,s)) for s in ('train','validation')]
    held={x for group in b.values() for x in group}
    a={k:[x for x in v if x not in held] for k,v in a.items()}
    return {k:v for k,v in a.items() if v},b

def lexicon(seed,val):
    names=devnames(seed) if val else prose.TRAIN
    templates=[g[0][i:] if val else g[0][:i] for g,i in zip((prose.WRITES,prose.REVERSED,prose.QUESTIONS),(9,9,4))]
    return names,templates

def dev(seed,val,pool):
    names,gs=lexicon(seed,val)
    rng=random.Random(seed+(2420000 if val else 1420000))
    for i in range(1536 if val else 4096):
        body=''
        gold={}
        people=rng.sample(names,5)
        rels=rng.choices(range(3),k=4)
        for j in range(5):
            x=people[j] if j<4 else people[0]
            y=people[j+1] if j<4 else ''
            chain=rels[j:j+1] if j<4 else rels[:1+i%4]
            r=' of the '.join(prose.REL[k] for k in reversed(chain))
            s=rng.choice(gs[rng.randrange(2) if j<4 else 2]).format(x=x,y=y,r=r)
            end=4096 if j==4 else 512+j*845+rng.randint(-100,100)
            body+=prose.filler(rng,pool,end-len(body)-len(s))+s
            gold[end-1]=[x,chain,y]
            if j<4: body+=' '
        yield body.encode(),gold
