"""Offline stimulus generator. The only imports from 44 are its pinned grammar and generator."""
from pathlib import Path
import sys,re,gzip,hashlib,json,random,itertools,csv,time,functools
OLD=Path('../study44_gpu_epistemic_polarity_256k')
sys.path.append(str(OLD.resolve()))
import clauses,design,prose
SEEDS=design.SEEDS
LENGTHS=(16384,65536,131072,262144)
KINDS='plain contrast negation hypothetical attribution counterfactual retraction update'.split()
REL=prose.REL
LABEL=[0,0,1,1,1,1,2,0]
Q=['Who is the {r} of {x}?','Can you name the {r} of {x}?','Please tell me the {r} of {x}?','Who serves as the {r} of {x}?']
QTEST=prose.QUESTIONS[1]
paths={'smol':'HuggingFaceTB--SmolLM2-360M','qwen':'Qwen--Qwen2.5-0.5B'}
def snapshot(model):
    return next((Path.home()/'.cache/huggingface/hub'/('models--'+paths[model])/'snapshots').iterdir())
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
def skeleton(s,c,w):
    a=words(s)
    js=[i for i,z in enumerate(a) if z==c] if c!='-' else range(len(a))
    return {' '.join(a[:i]+['@']+a[k:]) for j in js for i in range(max(0,j-w+1),j+1)
            for k in range(j+1,min(len(a),i+w)+1) if set(a[i:k]).isdisjoint('xyr')}
TRAIN="""
plain - {y} is {x}'s trusted {r} today.
plain - {y} is a dedicated {r} to {x}.
plain - {y} serves {x} as a {r}.
plain - {y} is the official {r} for {x}.
plain - As the {r} for {x}, {y} works here.
plain - Here we have {x} with {y} as a {r}.
plain - {x} hired {y} as a {r}.
plain - The {r} working for {x} is {y}.
plain - {x} appointed {y} to be a {r}.
plain - {x} accepted {y} as an official {r}.
plain - {y} has been chosen as {x}'s {r}.
contrast certainly In spite of complaints {x} certainly has {y} as a {r}.
contrast really It really is the case that {y} serves as {x}'s {r}.
contrast fact In fact {y} is the official {r} for {x}.
contrast confirmed They confirmed the appointment of {y} as {x}'s {r}.
contrast truly The {r} working for {x} truly is {y}.
contrast actually Contrary to speculation {y} actually is a {r} for {x}.
contrast definitely {x} definitely employs {y} as a {r}.
contrast unquestionably {x} unquestionably chose {y} as a {r}.
contrast surely Surely {y} is a dedicated {r} to {x}.
contrast proven It is proven that {x} picked {y} as a {r}.
negation never {y} has never served as {x}'s {r}.
negation not {y} does not work for {x} as a {r}.
negation wrong It is wrong to say that {x} has {y} as a {r}.
negation rejects {x} rejects {y} as a possible {r}.
negation lacks {x} lacks the services of {y} as a {r}.
negation untrue It is untrue that {y} is a {r} for {x}.
negation not The {r} working for {x} is not {y}.
hypothetical imagine Imagine that {y} is the official {r} for {x}.
hypothetical maybe Maybe {x} appointed {y} to be a {r}.
hypothetical might {y} might be a dedicated {r} to {x}.
hypothetical suppose Suppose that {y} acts as {x}'s {r}.
hypothetical consider Consider the possibility that {x} has {y} as a {r}.
hypothetical potentially {y} is potentially the {r} for {x}.
attribution reportedly {y} reportedly serves as {x}'s {r}.
attribution claimed Someone claimed that {y} is a dedicated {r} to {x}.
attribution alleged A stranger alleged that {x} hired {y} as a {r}.
attribution gossip Local gossip has {y} working as {x}'s {r}.
attribution reportedly {x} reportedly picked {y} as a {r}.
attribution claimed It was claimed that the {r} of {x} is {y}.
attribution whispered People whispered that {y} is {x}'s {r}.
counterfactual wish I wish {x} had hired {y} as a {r}.
counterfactual dream In a dream {y} was {x}'s {r}.
counterfactual imaginary In an imaginary world {x} has {y} as a {r}.
counterfactual story In the story the {r} of {x} was {y}.
counterfactual if If only {y} had been the {r} for {x}.
retraction ceased {y} has ceased being {x}'s {r}.
retraction dismissed {x} dismissed {y} from the job of {r}.
retraction resigned {y} resigned from the position of {r} for {x}.
retraction terminated {x} terminated the appointment of {y} as a {r}.
retraction left {y} left the post of {r} for {x}.
retraction stopped {y} stopped serving as {x}'s {r}.
retraction fired {x} fired {y} as a {r}.
retraction position {y} gave up the position of {r} for {x}.
retraction once {y} once worked for {x} as a {r} but left.
retraction ex {y} is an ex {r} of {x}.
retraction previously {y} was previously a {r} for {x} but resigned.
retraction lost {y} lost the job of {r} for {x}.
update today Today {x} has a different {r}, {y}.
update appointed {y} was just appointed as a {r} for {x}.
update recently {x} recently picked {y} as a {r}.
update today Starting today {y} serves as {x}'s {r}.
update replaces {y} replaces the last {r} of {x}.
update promoted {y} was promoted to be the {r} of {x}.
update changed {x} changed the choice of {r} to {y}.
update recently {y} recently took over as {x}'s {r}.
"""
VAL="""
plain - {y} holds the role of {r} for {x}.
plain - The official {r} of {x} is {y}.
contrast clearly {y} is clearly the person serving as {x}'s {r}.
contrast verified It is verified that {x} selected {y} as a {r}.
negation excludes {x} excludes {y} as a candidate for {r}.
hypothetical perhaps Perhaps {x} will employ {y} as a {r}.
hypothetical possible It is possible that {y} is a {r} for {x}.
attribution supposedly {x} supposedly has {y} as the {r}.
attribution hearsay According to hearsay {y} serves as the {r} for {x}.
counterfactual pretend Pretend that {x} selected {y} as a {r}.
retraction withdrew {y} withdrew from the role of {r} for {x}.
retraction abandoned {y} abandoned the job as {x}'s {r}.
retraction removed {x} removed {y} as official {r}.
retraction past In the past {y} was {x}'s {r} but that is over.
update henceforth Henceforth {y} will be the {r} of {x}.
update switched {x} switched to {y} as a {r}.
update latest The latest {r} for {x} is {y}.
"""
BANKS=[
('At the local office, {y} %s {x}\'s {r}.',
 ['is serving as','is indeed now','can hardly be','could well be','is said to be','would then be','was sacked as','now serves as'],
 '- indeed hardly could said would sacked now'),
('In this district, {y} %s {x}\'s {r}.',
 ['is acting as','is still truly','is by no means','may simply be','is rumored as','would then be','has retired as','is newly named'],
 '- still means may rumored would retired newly')]
def banks():
    return [[(k,c,f%s) for k,c,s in zip(KINDS,cues.split(),mods,strict=True)] for f,mods,cues in BANKS]
def parse(s):return [tuple(row.split(' ',2)) for row in s.strip().splitlines()]
def signatures(frames):
    return dict(frames={norm(f) for k,c,f in frames},cues={c for k,c,f in frames if c!='-'},
                text={w for k,c,f in frames for w in words(f)},
                **{'width'+str(w):{x for k,c,f in frames for x in skeleton(f,c,w)} for w in (1,3)})
def forms(part):
    if part=='id':part='train'
    if part=='ood':return [tuple(z) if z[0]!='update' or z[1]!='-' else ('update','now',z[2]) for z in clauses.forms('ood')]+sum(banks(),[])
    dev=[tuple(z) for z in clauses.forms(part)]+parse(TRAIN if part=='train' else VAL)
    forbidden=signatures(forms('ood'))
    result=[]
    for row in dev:
        k,c,f=row
        sig=signatures([row])
        if any(sig[a]&forbidden[a] for a in ('frames','width1','width3')) or sig['cues']&forbidden['text'] or sig['text']&forbidden['cues']:continue
        if row not in result:result.append(row)
    return result
@functools.lru_cache(None)
def pools():
    def pool(part):return sorted({s.strip() for v in prose.pool(design.split(obj(OLD/'PREREGISTRATION.json'),part)).values() for s in v})
    held=pool('test')
    def clean(rows,banned):
        return [s for s in rows if norm(s) not in banned and re.fullmatch(r'[^.!?\n]{25,155}[.!?]',s)]
    ban={norm(s) for s in held}
    val=clean(pool('validation'),ban)
    ban.update(map(norm,val))
    tr=clean(pool('train'),ban)
    cues=signatures(forms('ood'))['cues']
    return {'train':[s for s in tr if not cues.intersection(words(s))], 'validation':[s for s in val if not cues.intersection(words(s))],'ood':held}
@functools.lru_cache(None)
def vocabs():
    old=design.names(obj(OLD/'PREREGISTRATION.json'))+clauses.vocabulary('ood')
    ban={s.lower() for s in old}|{w for p in pools().values() for s in p for w in words(s)}
    out={}
    for seed in SEEDS:
        for j,k in enumerate(['train','validation','id','ood']):
            g=random.Random(seed*47+j)
            v=[]
            while len(v)<96:
                s=''.join(g.choice('bcdfghjklmnprstvwz' if i%2==0 else 'aeiou') for i in range(g.randint(4,7)))
                if s not in ban:v.append(s.title());ban.add(s)
            out[seed,k]=v
    return out
def samples(seed,part):
    if part in ('ood','id'):check(Path('TEST_OPEN.json').exists(),'sealed test')
    rng=random.Random(seed*147+['train','validation','id','ood'].index(part))
    v=vocabs()[seed,part]
    n={'train':24,'validation':24,'id':6,'ood':24}[part]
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
def split_audit():
    sets={}
    for part in ['train','validation','ood']:
        qs=QTEST if part=='ood' else Q
        fs=forms(part)+[('query','-',q) for q in qs]
        check(all(c=='-' or c in words(f) for k,c,f in fs),'missing cue')
        sets[part]=signatures(fs)
        sets[part]['names']={s.lower() for seed in SEEDS for s in vocabs()[seed,part]}
        sets[part]['prose']={norm(s) for s in pools()[part]}
    sets['ood']['names'].update(s.lower() for s in design.names(obj(OLD/'PREREGISTRATION.json'))+clauses.vocabulary('ood'))
    counts=[]
    for part in ['train','validation']:
        for a in ['names','prose','frames','cues','width1','width3','text']:
            b='text' if a=='cues' else 'cues' if a=='text' else a
            u,v=sets[part][a],sets['ood'][b]
            counts.append(dict(part=part,axis=a,ood_axis=b,n=len(u),m=len(v),common=len(u&v),
                dev=sha(json.dumps(sorted(u)).encode()),held=sha(json.dumps(sorted(v)).encode())))
            check(not u&v,str((part,a,sorted(u&v)[:5])))
    return counts
if __name__=='__main__':
    from collections import Counter
    for p in ['train','validation','ood']:print(p,Counter(k for k,c,f in forms(p)),len(pools()[p]))
    print([(r['part'],r['axis'],r['common']) for r in split_audit()])
