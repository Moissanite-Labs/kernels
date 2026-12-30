"""Quick per-file progress audit during a serialized run, read-only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from long_audit import *
if __name__=='__main__':
    import json,design
    plan=json.loads(Path('PREREGISTRATION.json').read_bytes())
    pool=prose.pool(split(plan,'test'))
    vocab=names(plan)
    for t in LONG:
        counts=defaultdict(Counter)
        for seed in SEEDS:
            if not Path(f'raw/S{seed}-{t}.gz').exists():
                continue
            data=packed(f'S{seed}-{t}')
            for cell in data['cells']:
                for (raw,m),row in zip(generate(seed+580000,t,cell['task'],pool,vocab),cell['rows']):
                    check(m['pin']==row['pin'],'prompt')
                    for k in ('nl5','cal'):
                        c=row['checks'][k]
                        counts[k].update(decisions(c,t))
                        counts[k].update(score(c['events'],raw,m,bytes.fromhex(row['out'][k])))
        for k,v in counts.items():
            print(t,k,dict(v))
