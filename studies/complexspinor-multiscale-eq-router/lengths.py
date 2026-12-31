"""Archive unchanged. The 2048 extension needs smaller jitter to keep all 16 gaps feasible."""
import prose
from prose import SUITES,TEST,fact,query,filler,offset_of,substitute,check
import hashlib

def generate(seed,t,d,suite,p,count=128):
    if t!=2048:
        return prose.generate(seed,t,d,suite,p,count)
    check(d==1952,'new distance')
    return short(seed,t,d,suite,p,count)

def short(seed,t,d,suite,p,count=128):
    """Each matched edit replaces the last edge destination and nothing else."""
    rng=prose.random.Random(1000000*seed+10*t+SUITES.index(suite))
    for pair in range(count):
        h=[1,2,3,1,1+pair%2][SUITES.index(suite)]
        names=rng.sample(TEST,36)
        chain=rng.choices(range(3),k=h)
        x=names[0]
        latest=suite=='overwrite'
        stale=names[4] if latest else ''
        y=names[h]
        other=rng.choice([z for z in TEST if len(z)==len(y) and z not in names[:5]])
        unused=[z for z in TEST if z not in names[:5]+[other]]
        rng.shuffle(unused)
        edges=[(names[i],r,names[i+1]) for i,r in enumerate(chain)]
        if latest:
            edges.insert(0,(x,chain[0],stale))
        decisive=len(edges)-1
        edges.append((x,(chain[0]+1)%3,unused.pop()))
        while len(edges)<16:
            edges.append((unused.pop(),rng.randrange(3),unused.pop()))
        order=list(range(1,16))
        rng.shuffle(order)
        order.insert(0,0)
        q=query(rng,1,x,chain)
        prefix=''
        gold=[]
        for j,i in enumerate(order):
            a,r,b=edges[i]
            reverse=False
            if suite=='passive':
                # One-hop reversed. Two-hop rotates reversed/active, active/reversed, both.
                reverse=(h==1 or (pair//2)%3 in (i,2)) if i<h else bool(rng.randrange(2))
            s=fact(rng,1,a,r,b,reverse)
            end=t-d if not j else t-d+j*(d-len(q)-1)//16+rng.randint(-8,8)
            prefix+=filler(rng,p,end-len(s)-len(prefix))
            if i==decisive:
                offset=len(prefix)+offset_of(s,b)
            prefix+=s+' '
            gold.append([len(prefix)-2,a,[r],b])
        prefix+=filler(rng,p,t-len(q)-len(prefix))+q
        gold.append([t-1,x,chain,''])
        check(len(prefix)==t and prefix.isascii() and prefix.isprintable() and
              not set('|~').intersection(prefix) and gold[0][0]==t-1-d,'format')
        for variant,target in enumerate([y,other]):
            text=substitute(prefix,offset,y,target)
            labels=[row.copy() for row in gold]
            labels[order.index(decisive)][3]=target
            yield text.encode(),dict(pair=pair,variant=variant,gold=labels,target=target,
                stale=stale,offset=offset,pin=hashlib.sha256(text.encode()).hexdigest())


