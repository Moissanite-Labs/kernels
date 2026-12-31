import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storage import check,filehash
from design import REF
from lock import verify_lock
verify_lock()
p=json.loads(Path('PREREGISTRATION.json').read_text())
check(filehash(REF.parent/'SHA256SUMS')==p['manifest'],'prior manifest')
with Path('TEST_OPEN.json').open('x') as f:
    json.dump(dict(open_ns=time.time_ns(),lock=filehash('LOCK.json')),f);f.write('\n')
for k,v in p['inputs'].items():
    check(filehash(REF/k)==v,k)
