from fixtures48 import *
def counterfactuals(seed):
    g=random.Random(seed+4800)
    for i in range(80):
        tr=trial(seed,16384,i%24)
        prefix=g.sample(tr['base'],i%7+1)+[tr['q']]
        # Change the continuation inside the first word of an unfinished fact,
        # then replace the following tail. Both byte sequences start identically.
        a,b=g.sample(tr['base'],2)
        cut=g.randint(1, min(3,len(a)-2))
        left=' '.join(prefix+[a[:cut]])
        right1=a[cut:]+' '+tr['branches']['retract'][0]+' '+tr['q']
        right2=b+' '+tr['branches']['update'][0]+' '+tr['q']
        yield left.encode('ascii'),right1.encode('ascii'),right2.encode('ascii')
