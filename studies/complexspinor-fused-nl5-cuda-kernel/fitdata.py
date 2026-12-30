import random, re, prose
from prose import check as require
def examples(seed,train):
    rng=random.Random(seed+36000)
    for _,fields in prose.training_rows(seed):
        buf=b''
        labels={}
        for s,x,y,action in fields:
            i=rng.randrange(len(train)-192)
            # Use the natural interior clauses. Exclude clipped ends from supervision.
            buf+=train[i:i+192]+b'\n'+s.encode()
            labels[len(buf)-1]=(x,y,action)
            buf+=b' '
        require(len(buf)<=1024,'episode size')
        yield buf.ljust(1024),labels

def prose_examples(seed,train):
    rng=random.Random(seed+36000)
    # These are training operands only, sampled from raw train tokens.
    pool=prose.pool(train)
    lexicon=sorted({w.decode() for w in re.findall(rb'[A-Za-z]+',train)
                    if 4<=len(w)<=7 and w.istitle()})
    for index,(_,fields) in enumerate(prose.training_rows(seed)):
        buf=b''
        labels={}
        for s,x,y,action in fields:
            if action and index%2:
                a,b=rng.sample(lexicon,2)
                s=re.sub(r"[A-Za-z]+",lambda m: a if m[0]==x else b if m[0]==y else m[0],s)
                x=a
                if y:
                    y=b
            buf+=prose.filler(rng,pool,188).encode()+s.encode()
            labels[len(buf)-1]=(x,y,action)
            buf+=b' '
        require(len(buf)<=1024,'episode size')
        yield buf.ljust(1024),labels

