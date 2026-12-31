"""Synthetic supervision and validation only. No archive or test access."""
import random
import prose
import re
import design

def lex(train):
    return sorted({w.decode() for w in re.findall(rb'[A-Za-z]+',train) if 4<=len(w)<=7 and w.istitle()})

def episodes(seed,pool,lexicon,diverse):
    title=random.Random(seed+381000)
    filler=random.Random(seed+382000)
    for i,(_,fields) in enumerate(prose.training_rows(seed+380000)):
        data=b''
        labels={}
        for sentence,x,y,act in fields:
            reverse=bool(y and sentence.index(y)<sentence.index(x))
            if diverse and i%2 and act:
                a,b=title.sample(lexicon,2)
                sentence=re.sub('[A-Za-z]+',lambda m: a if m[0]==x else b if m[0]==y else m[0],sentence)
                x,y=a,b if y else ''
            data+=prose.filler(filler,pool,188).encode()+sentence.encode()
            labels[len(data)-1]=(x,y,act,reverse)
            data+=b' '
        prose.check(len(data)<=1024,'episode length')
        yield data.ljust(1024),labels

def ordinary(seed,pool):
    rng=random.Random(seed+383000)
    for i in range(1024):
        yield prose.filler(rng,pool,1024).encode(),{}

def validation_names(seed,raw):
    words=set(w.lower() for w in re.findall('[A-Za-z]+',raw.decode()))|{w.lower() for w in prose.TRAIN}
    rng=random.Random(seed+481000)
    result=[]
    for n in range(4,8):
        while len(result)<16*(n-3):
            w=''.join(rng.choice('bcdfghjklmnprstvwz' if i%2==0 else 'aeiou') for i in range(n))
            if w not in words:
                result.append(w.title())
                words.add(w)
    return result

def validation(seed,pool,names):
    for t in (4096,8192):
        for task in ('passive','two','three','four'):
            yield t,task,list(design.generate(seed+480000,t,task,pool,names,grammar=0,count=32))
