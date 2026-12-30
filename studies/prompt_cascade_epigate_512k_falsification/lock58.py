import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibration58 import *
from register58 import plan
FILES=['calibration58.py','lock58.py','core58.py','bench58.py','PROTOCOL.md']
def lock_body():
    reg=obj('PREREGISTRATION.json')
    check(reg==dict(plan(),registered_ns=reg['registered_ns']),'registration')
    run=obj('raw/fit_instruct.run.json')
    check(run['cleanup_ok'] and Path('raw/fit_instruct.post_mib').read_text().split()[1]=='0','fit status')
    artifacts={'raw/dev'+str(s)+'.json':digest('raw/dev'+str(s)+'.json') for s in SEEDS}
    for row,s in zip(obj('raw/fit_instruct.freeze.json')['fits'],SEEDS,strict=True):
        p='raw/instruct'+str(s)+'.pt'
        check(row['seed']==s and row['sha']==obj('inputs/LOCK.json')['artifacts'][p],'prior head')
        artifacts[p]=row['sha']
    return dict(**selection(),artifacts=artifacts,sources={p:digest(p) for p in FILES},
                preregistration=digest('PREREGISTRATION.json'))
if __name__=='__main__':
    body=lock_body()
    for f,h in body['artifacts'].items():check(digest(f)==h,'artifacts')
    dump('LOCK.json',dict(**body,locked_ns=time.time_ns()),True)
    dump('TEST_OPEN.json',dict(lock=digest('LOCK.json'),opened_ns=time.time_ns()),True)
    print(body['arm'],body['fits'])
