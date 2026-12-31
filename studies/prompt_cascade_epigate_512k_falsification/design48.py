"""Frozen local fixtures for both banks. Held examples require TEST_OPEN."""
from pathlib import Path
import sys,re,gzip,hashlib,json,random,itertools,csv,time,functools
SEEDS=(24017,24043,24089)
LENGTHS=(16384,65536,131072,262144,524288)
KINDS='plain contrast negation hypothetical attribution counterfactual retraction update'.split()
REL=['mentor','friend','partner']
LABEL=[0,0,1,1,1,1,2,0]
Q=['Who is the {r} of {x}?','Can you name the {r} of {x}?','Please tell me the {r} of {x}?','Who serves as the {r} of {x}?']
def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(f):
    with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def obj(f):return json.loads(Path(f).read_bytes())
def dump(f,d,seal=False):
    p=Path(f)
    if seal:check(not p.exists(),'exists '+str(p))
    p.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n')
    if seal:
        p.chmod(0o444)
        h=p.with_suffix('.sha256')
        h.write_text(digest(p)+'  '+p.name+'\n');h.chmod(0o444)
def table(f,rows):
    rows=list(rows)
    with open(f,'w',newline='') as fp:
        w=csv.DictWriter(fp,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def readcsv(f):
    with open(f,newline='') as fp:return list(csv.DictReader(fp))
def words(s):return re.findall('[a-z]+',s.lower())
def norm(s):return ' '.join(words(s))
KINDS.append('double')
LABEL.append(0)
OLD=obj('inputs/old.json')
QTEST=OLD['questions']
FRESH=[line.split(' ',2) for line in Path('inputs/fresh.txt').read_text().splitlines()]
NEW=[line.split(' ',2) for line in Path('inputs/new.txt').read_text().splitlines()]
PARTS=('ood','fresh','new')
BANK=dict(zip(PARTS,['OOD-37','OOD-55','OOD-58']))
def forms(part):
    return {'ood':OLD['frames'],'fresh':FRESH,'new':NEW}[part]
def banks():return [OLD['frames'][-16:-8],OLD['frames'][-8:]]
@functools.lru_cache(None)
def vocabs():
    d={(s,'ood'):OLD['names'][str(s)] for s in SEEDS}
    taken={w for p in d.values() for w in p}
    for seed in SEEDS:
        rng=random.Random(seed+550000)
        v=d[seed,'fresh']=[]
        while len(v)<96:
            name=''.join(rng.choice('bcdfghjklmnprstvwz' if i%2==0 else 'aeiou') for i in range(rng.randint(4,7))).title()
            if name not in taken:v.append(name);taken.add(name)
    for seed in SEEDS:
        taken.update(n for s in SEEDS for row in json.loads(gzip.decompress(Path("inputs/pool"+str(s)+".gz").read_bytes()))["validation"] for n in [row[1],row[3]] if n)
        taken.update(n for s in SEEDS for n in json.loads(gzip.decompress(Path("inputs/pool"+str(s)+".gz").read_bytes()))["names"])
        rng=random.Random(seed+580001)
        v=d[seed,'new']=[]
        while len(v)<96:
            name=''.join(rng.choice('bcdfghjklmnprstvwz' if i%2==0 else 'aeiou') for i in range(rng.randint(4,7))).title()
            if name not in taken:v.append(name);taken.add(name)
    return d
def samples(seed,part):
    check(part in PARTS,'test data')
    if part in PARTS:check(Path('TEST_OPEN.json').exists(),'sealed test')
    rng=random.Random(seed*147+['train','validation','id','ood','fresh','new'].index(part))
    v=vocabs()[seed,part]
    n=24
    fs=forms(part)
    if part=='ood':fs=fs[:-16]
    for j,(k,c,f) in enumerate(fs):
        for i in range(n):
            x,y=rng.sample(v,2);r=i%3
            yield (k,c,j,-1,x,r,y,f.format(x=x,y=y,r=REL[r]))
    if part=='ood':
        for b,bank in enumerate(banks()):
            for i in range(96):
                x,y=rng.sample(v,2);r=i%3
                for j,(k,c,f) in enumerate(bank):
                    yield (k,c,len(fs)+8*b+j,96*b+i,x,r,y,f.format(x=x,y=y,r=REL[r]))

def select(part):
    global _domain
    check(part in PARTS,'domain')
    _domain=part
def domain():return _domain
def work():return 'raw/' if domain()=='ood' else 'raw/fresh/'
select('ood')
