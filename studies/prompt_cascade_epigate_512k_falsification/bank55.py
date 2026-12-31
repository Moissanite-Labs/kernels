"""Closed vocabulary audit. All words must have English Snowball outputs."""
from design48 import *
from prompts55 import *
from collections import Counter
@functools.lru_cache(None)
def stems(w):
    out={w}
    for suffix in ('ies','ied','ier','iest','ed','ing','er','est','es','s','ly','ness','ation','ment','able','al','ful','less','ity','ion','ically','ally','y'):
        if w.endswith(suffix) and len(w)-len(suffix)>=3:
            v=w[:-len(suffix)]
            out.update((v,v+'e'))
            if v[-1]==v[-2]:out.add(v[:-1])
            if suffix.startswith('i'):out.add(v+'y')
    return out
GROUPS=['plain','single','double','fiction','hypothesis','attribution','update','past']
Y=[0,1,0,1,1,1,0,2]
CUES={part:{c for _,c,_ in forms(part) if c!='-'} for part in PARTS}
def pool(seed):
    return json.loads(gzip.decompress(Path('inputs/pool'+str(seed)+'.gz').read_bytes()))
def training(seed):return pool(seed)['train']
def development(seed):return pool(seed)['validation']
def validation(seed):return development(seed)[:384]
def auxiliary(seed):
    rng=random.Random(55500+seed)
    names=pool(seed)['names']
    for j in range(120):
        x,y=rng.sample(names,2);r=j%3
        a,b=[
          ('{y} is the {r} for {x}', '{y} is not the {r} for {x}'),
          ('{x} employs {y} as a {r}', '{x} does not employ {y} as a {r}'),
          ('{y} acts as the {r} of {x}', '{y} never acts as the {r} of {x}'),
          ('{x} chose {y} as a {r}', '{x} did not choose {y} as a {r}')][j%4]
        seq=[a,b,('It is wrong that ' if j%2 else 'It is untrue that ')+b,
             ('Someone guessed that ' if j%2 else 'I wonder if ')+a,
             ('In a story ' if j%2 else 'Suppose ')+a,
             ('They alleged that ' if j%2 else 'Gossip suggests that ')+a,
             ('As of today {y} is the {r} of {x}' if j%2 else '{y} is the latest {r} chosen by {x}'),
             ['{y} was once the {r} for {x}', '{y} served in the past as the {r} of {x}',
              '{y} was the {r} of {x} until yesterday','{y} previously served as the {r} for {x}'][j%4]]
        for k,f in zip(GROUPS,seq,strict=True):
            t=f.format(x=x,y=y,r=REL[r])
            yield [k,x,[r],y,t[:1].upper()+t[1:]+'.']
def banks_to_check():
    for s in SEEDS:
        yield str(s)+'train',training(s)
        yield str(s)+'validation',development(s)
        yield str(s)+'pairs',list(auxiliary(s))
    yield 'instructions', [['prompt','user '+p+' assistant'] for p in PROMPTS+['Alice Bob']]
def vocabulary(rows):return {w for *_,s in rows for w in words(s)}
def complete_vocab():
    return set.union(*CUES.values(),*(vocabulary(rows) for _,rows in banks_to_check()),
                     *(vocabulary(forms(p)) for p in CUES))
def english():
    import ctypes as c
    lib=c.CDLL('libstemmer.so.0')
    lib.sb_stemmer_new.restype=c.c_void_p
    lib.sb_stemmer_stem.restype=c.c_char_p
    lib.sb_stemmer_stem.argtypes=[c.c_void_p,c.c_char_p,c.c_int]
    lib.sb_stemmer_delete.argtypes=[c.c_void_p]
    lib.sb_stemmer_delete.restype=None
    ptr=lib.sb_stemmer_new(b'english',None)
    check(ptr,'English Snowball unavailable')
    try:return {w:lib.sb_stemmer_stem(ptr,w.encode(),len(w)).decode() for w in sorted(complete_vocab())}
    finally:lib.sb_stemmer_delete(ptr)
def overlaps(v,c,snow):
    roots=set.union(*(stems(w) for w in c))
    eng={snow[w] for w in c}
    return [v&c,{w for w in v if stems(w)&roots},{w for w in v if snow[w] in eng}]
def audit(rows,snow=None):
    if snow is None:snow=stem_table()
    v=vocabulary(rows)
    hit=overlaps(v,set.union(*CUES.values()),snow)
    check(not any(hit),'cue intersection '+str(hit))
    return dict(counts=dict(Counter(r[0] for r in rows)),vocabulary=len(v),cue_hits=len(hit[0]),
                stem_hits=len(hit[1]),snowball_hits=len(hit[2]),sha256=sha(json.dumps(rows,sort_keys=True).encode()))
@functools.lru_cache(None)
def stem_table():return json.loads(gzip.decompress(Path('inputs/english.gz').read_bytes()))
def quarantine(local=False):
    snow=stem_table()
    check(set(snow)==complete_vocab(),'complete vocabulary')
    if local:check(english()==snow,'English Snowball provenance')
    check([len(CUES[p]) for p in PARTS]==[37,24,24] and len(FRESH)==24,'inventory')
    check(set(k for k,c,f in FRESH)==set(KINDS) and all(c in words(f) for k,c,f in FRESH),'categories')
    for a,b in itertools.permutations(PARTS,2):
        check(not any(overlaps(vocabulary(forms(a)),CUES[b],snow)),'cross bank cues')
    rows=dict(banks_to_check())
    devnames=set()
    for seed in SEEDS:
        tr=training(seed)+list(auxiliary(seed))
        val=development(seed)
        check(not vocabulary(tr)&{n.lower() for _,a,_,b,_ in val for n in [a,b] if n},'names')
        devnames.update(n for _,a,_,b,_ in tr+val for n in [a,b] if n)
        for i in range(0,384,8):
            group=val[i:i+8]
            check([a[0] for a in group]==GROUPS and len({(r[1],tuple(r[2]),r[3]) for r in group})==1,'octet')
    names=[x for xs in vocabs().values() for x in xs]
    check(len(set(names))==len(names)==864 and not set(names)&devnames,'test names')
    return dict(banks={k:audit(v,snow) for k,v in rows.items()},cues={k:sorted(v) for k,v in CUES.items()},
                held_sha=sha(' '.join(sorted(CUES['ood'])).encode()),english_types=len(snow),cross_hits=[0,0,0])
def g0(local=False):
    result=quarantine(local)
    check(len(NEW)==24 and set(k for k,c,f in NEW)==set(KINDS) and all(c in words(f) for k,c,f in NEW),'new inventory')
    idv=set.union(*(vocabulary(rows) for _,rows in banks_to_check()))
    for a,b in itertools.combinations([idv,*CUES.values()],2):
        check(a.isdisjoint(b),'exact disjointness')
        assert a.isdisjoint(b)
    return result
