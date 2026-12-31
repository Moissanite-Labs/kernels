"""Provenance and shared controls for the CPU-only audit."""
from pathlib import Path
import ast,gzip,json,time
from design import REF,SEEDS,sha
from lock import verify_lock,selection
from storage import filehash,check

class Context:
    def __init__(self):
        self.plan=p=json.loads(Path('PREREGISTRATION.json').read_bytes())
        self.arms=p['arms']
        self.readers=self.arms[2:]
        self.delta=verify_lock()
        self.lock=json.loads(Path('LOCK.json').read_bytes())
        check(filehash(REF.parent/'SHA256SUMS')==p['manifest'],'archive seal')
        self.manifest={line[66:]:line[:64] for line in (REF.parent/'SHA256SUMS').read_text().splitlines()}
    def prior(self,path):
        b=(REF.parent/path).read_bytes()
        check(sha(b)==self.manifest[path],'prior '+path)
        return json.loads(gzip.decompress(b)) if path.endswith('.gz') else b
    def model(self,data,seed,k):
        arm='A' if k==self.arms[0] else 'C'
        heads=self.lock['sources'][str(seed)]['heads'] if k in self.readers else {}
        check(data['src']==dict(core=self.plan['cores'][arm+str(seed)]['final'],heads=heads)
              and data['extra']==4340224,'model provenance')
    def preflight(self):
        p=self.plan
        check(Path('PREREGISTRATION.sha256').read_text()==filehash('PREREGISTRATION.json')+'  PREREGISTRATION.json\n','preregistration')
        check(p['seeds']==list(SEEDS) and p['prior']==filehash(REF.parent/'PREREGISTRATION.json')
              and p['brief']==filehash('BRIEF.md'),'design provenance')
        for k,v in p['inputs'].items():
            check(filehash(REF/k)==v,'transport')
        for seed in SEEDS:
            check(self.lock['sources'][str(seed)]==dict(core=p['cores'][f'C{seed}']['final'],
                heads=dict(nl5=json.loads((REF/f'J{seed}.json').read_bytes())['heads']['nl5']['final'])),'locked source')
        opened=json.loads(Path('TEST_OPEN.json').read_text())
        check(self.lock==dict(**selection(),locked_ns=self.lock['locked_ns']) and opened['lock']==filehash('LOCK.json'),'lock selection')
        check(p['registered_ns']<self.lock['locked_ns']<opened['open_ns'],'chronology')
        for f in [*Path('.').glob('*.py'),*Path('snapshots').glob('*.py')]:
            check(not any(isinstance(n,ast.Assert) for n in ast.walk(ast.parse(f.read_bytes()))),'bare assert '+str(f))

def validate_inputs(ctx):
    import samples,prose
    from design import split
    from storage import read
    from replay import replay
    from audit_long import eventcheck
    raw=split(ctx.plan,'validation')
    pool=prose.pool(raw,exclude=prose.TRAIN)
    for seed in SEEDS:
        data=read(f'V{seed}')
        rows=data['rows']
        actual=[(raw[i:i+8192],{},'wiki') for i in range(0,len(raw),8192)]
        for t,task,examples in samples.validation(seed,pool,samples.validation_names(seed,raw)):
            actual.extend((x,m,task) for x,m in examples)
        check(len(rows)==len(actual) and data['src']==ctx.lock['sources'][str(seed)],'validation size')
        for (x,m,task),r in zip(actual,rows):
            check((r['T'],r['pin'],r['target'],r['gold'],r['task'])==
                  (len(x),sha(x),m.get('target',''),m.get('gold',[]),task),'validation binding')
            eventcheck(seed,x,r['ev'])
            check([e[5] for e in r['ev']]==replay(r['ev'],'MINMARG-32')[2],'validation priority')
