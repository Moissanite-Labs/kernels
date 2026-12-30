"""Deterministic challenge streams. No model calls or external data."""
import random
import prose
from margin import margin

def overflow(seed,n,vocab):
    rng=random.Random(seed*100+n)
    words=rng.sample(vocab,64)
    facts=[]
    text=''
    for j in range(n):
        x,y,r=words[j],words[(j+13)%64],j%3
        text+=prose.fact(rng,1,x,r,y)
        facts.append([len(text)-1,x,[r],y,margin(seed,r,46)])
        text+=' '
    return text.encode(),facts

def challenges(seed,vocab):
    rng=random.Random(seed+410000)
    for i in range(64):
        x,old,new=rng.sample(vocab,3)
        r=i%3
        a=prose.fact(rng,1,x,r,old)
        b=prose.fact(rng,1,x,r,new)[:-1]+'!'
        text=(a+' '+b+' '+prose.query(rng,1,x,[r])).rjust(192)
        yield text.encode(),[x,r,old,new]

def probes(vocab):
    for kind in ('lower','tie','reject','clean'):
        ev=[[j,vocab[j],[0],vocab[j+1],10. if kind=='lower' and j==0 else 5.] for j in range(32)]
        ev.append([32,vocab[0],[0],vocab[37],1. if kind=='lower' else 5.])
        if kind!='clean':
            ev.append([33,vocab[36],[0],vocab[38],{'lower':3.,'tie':5.,'reject':2.}[kind]])
        yield kind,ev

def distractors(seed,vocab):
    """Quoted examples, negation and hypothetical fragments do not assert a replacement."""
    rng=random.Random(seed+427000)
    for j in range(192):
        x,y,z=rng.sample(vocab,3)
        r=j%3
        name=prose.REL[r]
        base=prose.fact(rng,1,x,r,y)
        q=prose.query(rng,1,x,[r])
        alt=[f'For {x}, {z} does not serve as a {name}.',
             f'Imagine if {x} now counts {z} as a trusted {name}.',
             f'The fictional example reads "{prose.WRITES[1][1].format(x=x,y=z,r=name)}"'][(j//3)%3]
        text=(base+' '+alt+' '+q).rjust(256)
        yield text.encode(),[x,r,y,z],['negated','hypothetical','quoted'][(j//3)%3],text.index('.',text.index('.')+1)
