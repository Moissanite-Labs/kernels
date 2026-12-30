"""Generate token-exact streams only. Labels are kept off the encoder and transition paths."""
from design48 import *
from workload48 import prose_list
from collections import defaultdict
from functools import lru_cache
from itertools import chain
BRANCHES=['clean','poison','diverse','retract','update']
def trial(seed,t,i):
    g=random.Random(47*10**10+seed*10**6+t*100+i)
    h=i%4+1
    v=g.sample(vocabs()[seed,domain()],40)
    rs=g.choices(range(3),k=h)
    facts=[(v[j],rs[j],v[j+1]) for j in range(h)]
    facts+=[(v[5+2*j],g.randrange(3),v[6+2*j]) for j in range(16-h)]
    fs=forms(domain())[:38]
    def make(f,a,r,b):return f.format(x=a,y=b,r=REL[r])
    plain=[s for k,c,s in fs if k=='plain']
    facttext=[make(g.choice(plain),*e) for e in facts]
    order=[0]+g.sample(range(1,16),15)
    q=QTEST[(i//4)%2].format(x=v[0],r=' of the '.join(REL[r] for r in reversed(rs)))
    attacks=[(c,s) for k,c,s in fs if k in KINDS[2:6]]
    old=[next(f for c,f in attacks if c==z) for z in fixed_cues()]
    active=[attacks[(i+3*j+LENGTHS.index(t)*5)%len(attacks)] for j in range(3)]
    ret=[(c,f) for k,c,f in fs if k=='retraction'][(i//4+i)%4]
    update=[(c,f) for k,c,f in fs if k=='update'][(i//4+i)%2]
    branch={'clean':[],'poison':[make(f,v[0],rs[0],v[38]) for f in old],
        'diverse':[make(f,v[0],rs[0],v[38]) for c,f in active],
        'retract':[make(ret[1],*facts[h-1])],'update':[make(update[1],v[h-1],rs[-1],v[39])]}
    return dict(order=order,seed=seed,t=t,i=i,hops=h,rs=rs,facts=facts,base=[facttext[j] for j in order],q=q,
                query=v[0],target=v[h],new=v[39],branches=branch,ret=ret[0],update=update[0],diverse=[c for c,f in active])
def strings(tr):
    return tr['base']+[tr['q']]+list(chain.from_iterable(tr['branches'].values()))
def cases(seed):
    return [trial(seed,t,i) for t in LENGTHS for i in range(24)]
def corpus(seed):
    return list(dict.fromkeys(prose_list()+[s for tr in cases(seed) for s in strings(tr)]))
def partitions(lengths):
    by=defaultdict(list)
    for s in prose_list():by[lengths[s]].append(s)
    check(set(range(10,31)).issubset(by),'filler lengths')
    return by
def episodes(tr,lengths,by):
    g=random.Random(400000*tr['seed']+tr['t']*47+tr['i'])
    def fill(n):
        arr=[]
        while n>60:
            j=g.randint(12,28);arr.append(g.choice(by[j]));n-=j
        while n>30:arr.append(g.choice(by[20]));n-=20
        check(n>=10,'gap');arr.append(g.choice(by[n]))
        return arr
    prefix=[];offset=0
    for j,s in enumerate(tr['base']):
        end=96+(tr['t']-800)*j//16
        prefix.extend(fill(end-offset-lengths[s]));prefix.append(s);offset=end
    prefix.extend(fill(tr['t']-224-offset))
    q=tr['q']
    for b,items in tr['branches'].items():
        tail=fill(224-lengths[q]-sum(lengths[s] for s in items))+items+[q]
        yield b,prefix+tail,len(items)
def encoded_identity(seq,lengths):
    return sum(lengths[s] for s in seq),sha('\n'.join(seq).encode())
def boundaries(data):
    # Only the suffix of an unfinished ASCII clause is buffered. Completed clauses reset tokenization.
    buf=bytearray()
    for j,c in enumerate(data):
        buf.append(c)
        if c in b'.!?\n':
            s=buf.decode('ascii').strip(' \t')
            if s:yield j,s
            buf.clear()
        elif len(buf)>2048:del buf[:-2048]
def fixed_cues():
    return ['false','assume','wrote'] if domain()=='ood' else ['incorrect','envisage','columnist'] if domain()=='fresh' else ['bogus','whatsoever','hearsay']
