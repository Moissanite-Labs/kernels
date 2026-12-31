"""ID-only risk control. Group-held-out thresholds with a global refit."""
from bank55 import *
from semantic58 import *
from collections import Counter
NEG=['single','fiction','hypothesis','attribution']
def data(arm):
    hist=Counter()
    for seed in SEEDS:
        d=obj('raw/dev'+str(seed)+'.json')
        check(len(d['ptr'])==384,'dev size')
        seen=set()
        for i,(r,p) in enumerate(zip(validation(seed),d['ptr'],strict=True)):
            g=r[0]
            fold=NEG.index(g) if g in NEG else (i//8//4)%4
            y=Y[i%8]
            op=operand(p)
            if op[2]:
                text=anonymize(r[-1],op)
                seen.add(text)
                f,t=score(arm,d['prompts'][arm][text])
            else:f=t=-1e6
            check(math.isfinite(f) and math.isfinite(t),'ID score')
            hist[fold,y,f,t]+=1
        check(seen==set(d['prompts'][arm]),'dev coverage')
    return hist
def counts(hist,w):
    m=[[0]*9 for _ in NEG]
    for (fold,y,f,t),n in hist.items():
        if y==1 and f==-1e6:continue
        m[fold][y*3+decide(f,t,w)]+=n
    return m
def risk(v):return v[3]/sum(v[3:6])
def utility(m):
    a,b,c,d,e,f,g,h,i=map(sum,zip(*m))
    return .4*(a+e+i)/(a+b+c+d+e+f+g+h+i)+.35*2*i/(c+f+i+g+h+i)+.25*a/(a+b+c)
def calibrate(arm):
    hist=data(arm)
    # For each time threshold and minimum factual threshold, estimate the
    # smallest grid threshold satisfying NP on the other three groups.
    # Evaluate the held family once with that fit. Refit using all groups.
    best=None
    fs=[j/4 for j in range(-32,33)]+[100.]
    for t in [j/4 for j in range(-24,25)]:
        grid=[counts(hist,[f,t]) for f in fs]
        required=[next(i for i,m in enumerate(grid) if risk(m[k])<=.015) for k in range(4)]
        train=[max(required[j] for j in range(4) if j!=k) for k in range(4)]
        for floor in range(len(fs)):
            ix=[max(floor,j) for j in train]
            cv=[grid[j][k] for k,j in enumerate(ix)]
            if max(map(risk,cv))>.015:continue
            refit=max(floor,max(required))
            key=(utility(cv),-abs(t),-abs(fs[refit]),-floor)
            if best is None or key>best:
                best=key
                pick=dict(thresholds=[fs[refit],t],cv_utility=key[0],floor=fs[floor],
                          folds=[dict(group=g,train_min=fs[train[k]],f=fs[ix[k]],t=t,
                                      cv=cv[k],refit=grid[refit][k],risk=risk(cv[k]),
                                      refit_risk=risk(grid[refit][k])) for k,g in enumerate(NEG)])
    return pick
def selection():
    fits={a:calibrate(a) for a in [ONLY,VER]}
    arm=max([VER,ONLY],key=lambda a:fits[a]['cv_utility'])
    return dict(arm=arm,fits=fits,winner='instruct',hybrid={str(s):hybrid_w(s) for s in SEEDS})
