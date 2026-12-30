"""Post-lock transfer only. Inputs remain local to this study after this step."""
import sys,json,shutil,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lock import verify_lock
from design import split
from storage import filehash
winner=verify_lock()
root=Path('../reference-heads')
receipt=dict(start_ns=time.time_ns(),winner=winner,lock=filehash('LOCK.json'))
for name in ['test.utf8.gz','PREDICTIONS.csv']:
    with (root/name).open('rb') as src,(Path('inputs')/name).open('xb') as dst:
        shutil.copyfileobj(src,dst)
    receipt[name]=filehash(Path('inputs')/name)
split(json.loads(Path('PREREGISTRATION.json').read_text()),'test')
Path('TEST_OPEN.json').write_text(json.dumps(receipt,indent=2)+'\n')
