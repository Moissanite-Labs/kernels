"""Fixed update, ordinary overwrite and retraction streams."""
import random
from clauses import forms,vocabulary
import prose

def issues(seed):
    rng=random.Random(seed+441000)
    vocab=vocabulary('ood')
    frames=[(k,c,s) for k,c,s in forms('ood') if k in {'retraction','update'}]
    frames.append(('ordinary','-',None))
    for kind,cue,s in frames:
        for j in range(96):
            x,y,z=rng.sample(vocab,3)
            rel=j%3
            old=prose.fact(rng,1,x,rel,y)
            q=prose.query(rng,1,x,[rel])
            dest=y if kind=='retraction' else z
            new=s.format(x=x,y=dest,r=prose.REL[rel]) if s else prose.fact(rng,1,x,rel,z)
            text=(' '.join([old,new,q])).rjust(256).encode()
            yield text,[kind,cue,x,rel,y,dest]
