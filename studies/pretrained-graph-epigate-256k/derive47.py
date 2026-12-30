from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from metrics47 import *
import failures47,auditlive47,analysis47,auditold47,auditstreams47,ref47,evidence47,summary47
def collect(stages,strict=False):
    tables={}
    if 'g1' in stages:
        tables['VALIDATION']=selection(list(DEPTH))[1]
        tables.update(analysis47.evaluate());tables.update(summary47.describe(tables))
    if 'shared' in stages:tables.update(auditold47.audit(strict))
    if 'streams' in stages:
        tables.update(auditstreams47.audit())
        tables.update(failures47.detail(tables))
    if 'read' in stages:tables.update(summary47.readout(tables))
    if 'parity' in stages:tables.update(ref47.replay())
    if 'device' in stages:tables.update(evidence47.performance())
    if 'live' in stages:tables.update(auditlive47.audit())
    if 'workers' in stages:tables.update(evidence47.workers())
    if 'tokens' in stages:tables['TOKEN_AUDIT']=evidence47.token_audit()
    return tables
stages=['g1','shared','streams','read','parity','device','workers','tokens','live']
if __name__=='__main__':
    for k,v in collect(sys.argv[1:] or stages).items():
        table(k+'.csv',v);print(k,len(v))
