import sys,time,json,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lock import verify_lock,selection,check,filehash
p=verify_lock()
check(p.pop('locked_ns')<time.time_ns() and p==selection(),'selection')
with open('TEST_OPEN.json','x') as f: json.dump(dict(opened_ns=time.time_ns(),lock=filehash('LOCK.json')),f)
Path('TEST_OPEN.json').chmod(0o444)
for name,digest in json.loads(Path('PREREGISTRATION.json').read_bytes())['manifests'].items():
    path=Path('..')/name
    check(filehash(path/'SHA256SUMS')==digest,'manifest')
    with open('raw/'+name+'.checks','x') as f:
        subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=path,check=True,stdout=f)
