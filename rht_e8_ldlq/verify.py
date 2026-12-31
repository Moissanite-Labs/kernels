"""Deterministic audit. Recompute, check native traces, and reject actual mutations."""
import ast, csv, hashlib, json, math, resource, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from common import check, sha, path, rss, ROOT, RESULTS, SHAPES
from prepare import verify_inputs
from study import load, peak, comparisons, ledger, csv_rows
from measure import aggregate
from rht import METHODS
from groups import GROUPED, WIDE
from matched import MATCH
from extra import EXTRA
import ridge, oracle, engine, engine_report
from profile_check import verify_profiles
from rotation import signs, hadamard
from codec import pack, unpack_codes

def inputs():
    expected=load('inputs')
    expected.pop('rss_kib')
    check(verify_inputs()==expected,'input digests')
    check(load('capture')['scores']==ridge.legacy('capture')['scores'],'teacher reproduction')
    for split in ['cal','eval']: ridge.check_capture(split)
    for file in ROOT.glob('*.py'):
        check(not any(isinstance(n,ast.Assert) for n in ast.walk(ast.parse(file.read_bytes()))),file)
    return expected['token_hashes']

def rotations():
    receipt=load('orthogonal')
    digest=hashlib.sha256()
    for side in 'rd':
        for b in (64,128):
            data=receipt['rotations'][side+str(b)]
            check(data['matrices']==210 and data['probes']==3 and
                  0<=data['max_abs_f64']<=data['max_abs_f32']<1e-5,'orthogonality')
            for l in range(30):
                for n in SHAPES:
                    digest.update(signs(l,n))
                    if side=='d': digest.update(signs(l,n,True))
    check(digest.hexdigest()==receipt['signs_sha256'],'sign digest')
    # Independent parity formula for the basis, including 128+64 tails.
    for b in (64,128):
        H=np.zeros((192,192))
        for j in range(0,192,b):
            k=min(b,192-j)
            for x in range(k):
                H[j+x,j:j+k]=[(-1)**((x&z).bit_count())/math.sqrt(k) for z in range(k)]
        check(np.max(abs(hadamard(np.eye(192),b)-H))<1e-15,'Sylvester')
    # Every legal code is exercised, including zero and the maximum rank.
    for bits,n in [(12,3985),(15,31361)]:
        ids=np.arange(n+(-n)%72,dtype='u2').reshape(-1,72)%n
        y=engine.cm.book()[ids].reshape(len(ids),576)
        check(np.array_equal(unpack_codes(bits,pack(bits,y,ids),576),y),'rank round trip')
    return sha(RESULTS/'orthogonal.json')

def errors():
    hashes={}
    for label,methods in [('ood',METHODS),('grouped',GROUPED),('fixed',EXTRA),('widegroups',WIDE),('matched',MATCH)]:
        file=RESULTS/(label+'.csv')
        record=load(label)
        hashes[label]=sha(file)
        check(hashes[label]==record['sha256'] and set(record['metrics'])==set(methods),label)
        with file.open() as f: rows=list(csv.DictReader(f))
        if label=='ood':
            check(aggregate(rows)==record['metrics'],'aggregate R2')
        else:
            wanted={(l,n) for l in range(30) for n in SHAPES}
            for key in methods:
                subset=[r for r in rows if r['method']==key]
                check(len(subset)==210 and {(int(r['layer']),r['proj']) for r in subset}==wanted,key)
                for col,d in [('f',106168320),('ood',155520)]:
                    value=sum(float(r[col]) for r in subset)/d
                    check(value==record['metrics'][key][col+'_mse'],key)
        check(len(rows)==210*len(methods) and all(math.isfinite(float(r[c])) and float(r[c])>=0
              for r in rows for c in ('f','ood')),label+' raw')
    records=load('mechanism')['observations']
    check(len(records)==12,'down outliers')
    for row in records:
        if not row['method'].endswith('D'):
            base=next(t for t in records if t['layer']==row['layer'] and t['method']==row['method'][:-1]+'D')
            check(math.isclose(base['sse']+row['delta_cross']+row['delta_quadratic'],row['sse'],
                               rel_tol=1e-8),'scale change')
    return hashes

def replay():
    engine_report.verify()
    import grouped_engine_report
    grouped_engine_report.verify()
    grouped_engine_report.verify(wide=True)
    engine.BITS.update(engine.FIXED_SCALE)
    dll=engine.native()
    shared=engine.constants()
    expected=load('engine')['methods']|load('engine_d')['methods']
    for method,rec in expected.items():
        model=engine.read_model(dll,method,shared)
        for t in (1,8):
            actual,_,_=engine.run(dll,model,engine.prompt_ids(),t,3,True)
            check({key:engine.digest(v) for key,v in actual.items()}==rec['hashes'],(method,t))
        del model
    from grouped_engine import PACKS,wide_packs
    for stem,fmt in [('grouped_engine',PACKS),('wide_engine',wide_packs())]:
        engine.BITS.update(fmt)
        dll=engine.native(stem+'.so')
        for method,rec in load(stem+'_check')['methods'].items():
            model=engine.read_model(dll,method,shared)
            for t in (1,8):
                actual,_,_=engine.run(dll,model,engine.prompt_ids(),t,3,True)
                check({key:engine.digest(v) for key,v in actual.items()}==rec['hashes'],(method,t))
            del model
            expected[method]=rec
    b=load('batch_san')
    check(b['asan_ubsan'] and b['projections']==210 and b['outputs']==1244160 and
          b['mismatches']==0,'batch sanitizer')
    return dict(raw=2*len(expected)*466560,logits=2*len(expected)*147456,
                mismatches=0,ulp=0,clock=sha(RESULTS/'engine_time.json'),
                loaded=sha(RESULTS/'engine_loaded.json'))

def main():
    summary=dict(inputs=inputs(),rotations=rotations(),r1=ridge.verify(),
                 oracle=oracle.verify(),profiles=verify_profiles(),r2=errors())
    rows=ledger(verify_hash=True)
    check((RESULTS/'all.csv').read_text()==csv_rows(rows),'all scores and bytes')
    check(load('paired')['pairs']==comparisons(rows),'paired windows')
    killed=summary['oracle']['killed']+summary['r1']['killed']+list(load('engine_mutants')['killed'])
    check(len(set(killed))==len(killed)==19,'mutation inventory')
    summary.update(models=len(rows),killed=killed,score_sha256=sha(RESULTS/'all.csv'),replay=replay())
    check(peak()[1]<=819200,'RSS')
    peak_child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    check(peak_child<=819200,'compiler RSS')
    if len(sys.argv)>1:
        (ROOT/'build'/(sys.argv[1]+'.rss')).write_text(f'{rss()} {peak_child}\n')
    print(json.dumps(summary,sort_keys=True,separators=(',',':')))

if __name__=='__main__': main()
