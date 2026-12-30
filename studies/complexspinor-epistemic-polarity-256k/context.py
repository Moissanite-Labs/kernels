"""Reconstruct identities, disjointness and validation experiments using the stdlib."""
from pathlib import Path
import ast,gzip,json,hashlib,math,zipfile,struct
from collections import Counter
from design import REF,SEEDS,sha,split,names,LONG
import prose
from lock import verify_lock,selection
from storage import filehash,check,read

OLD=Path('../prior_span_confidence_256k')
def signed(items):
    return sha(('\n'.join(sorted(items))+'\n').encode())
def signatures(seed,core):
    # Rebuild the concatenated FP32 checksums straight from the transport.
    with zipfile.ZipFile(REF/f'C{seed}.npz') as z:
        tensors=[z.read(name) for name in z.namelist()]
        master=b''.join(b[10+int.from_bytes(b[8:10],'little'):] for b in tensors)
        check(len(master)==2240256*4 and sha(master)==core,'core parameters')
    result={'core':core}
    with zipfile.ZipFile(REF/f'router{seed}.npz') as z:
        frozen=b''
        for layer,suffixes in [('W_mem',['weight']),('local',['weight','bias']),('refine',['weight','bias']),
                                 ('pointer',['weight','bias']),('event',['0.weight','0.bias','2.weight','2.bias'])]:
            raw=b''
            for suffix in suffixes:
                b=z.read('nl5/'+layer+'.'+suffix+'.npy')
                check(b[:8]==b'\x93NUMPY\x01\x00' and b"'<f4'" in b[:128],'dtype')
                raw+=b[10+int.from_bytes(b[8:10],'little'):]
            result[layer]=sha(raw)
            if layer!='event':frozen+=raw
        check(len(frozen)==19270*4 and len(raw)==419*4,'prefix count')
        result.update(prefix=sha(frozen),nl5=sha(frozen+raw))
    return result

class Context:
    def __init__(self):
        self.plan=p=json.loads(Path('PREREGISTRATION.json').read_bytes())
        self.arms=p['arms']
        self.readers=self.arms[2:]
        self.lock=verify_lock()
        self.delta={s:verify_lock(s) for s in SEEDS}
        self.expected={s:signatures(s,p['cores']['C'+str(s)]['final']) for s in SEEDS}
        self.dev=set()
        self.test=set()
        self.test_names=names(p)
    def model(self,data,seed,k):
        arm='A' if k==self.arms[0] else 'C'
        heads=dict(nl5=self.expected[seed]['nl5']) if k in self.readers else {}
        check(data['src']==dict(core=self.plan['cores'][arm+str(seed)]['final'],heads=heads)
              and data['extra']==4340224,'model provenance')
    def preflight(self):
        p=self.plan
        check(Path('PREREGISTRATION.sha256').read_text()==filehash('PREREGISTRATION.json')+'  PREREGISTRATION.json\n','preregistration')
        check(p['seeds']==list(SEEDS) and p['long']['lengths']==list(LONG) and p['long']['pairs']==[32]*4+[16]
            and p['brief']==filehash('REGISTERED_BRIEF.md'),'design provenance')
        for name,digest in p['manifests'].items():
            parent=Path('..')/name
            check(filehash(parent/'SHA256SUMS')==digest,'parent manifest')
            pins=(parent/'SHA256SUMS').read_text().splitlines()
            if name.startswith('prior_precast'):pins=[z for z in pins if z[66:].startswith('inputs/')]
            for line in pins:check(filehash(parent/line[66:])==line[:64],'parent '+line[66:])
        for name,v in p['inputs'].items():check(filehash(REF/name)==v,'transport')
        for seed in SEEDS:
            check(self.expected[seed]['nl5']==json.loads((REF/f'J{seed}.json').read_bytes())['heads']['nl5']['final'],'nl5')
        opened=json.loads(Path('TEST_OPEN.json').read_text())
        check(self.lock==dict(**selection(),locked_ns=self.lock['locked_ns']) and opened['lock']==filehash('LOCK.json'),'lock selection')
        check(p['registered_ns']<self.lock['locked_ns']<opened['opened_ns'],'chronology')
        for f in [*Path('.').glob('*.py'),*Path('snapshots').glob('*.py')]:
            check(not any(isinstance(n,ast.Assert) for n in ast.walk(ast.parse(f.read_bytes()))),'bare assert '+str(f))
