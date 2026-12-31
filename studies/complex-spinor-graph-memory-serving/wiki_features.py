"""Optional offline regeneration of masked byte classes and test prefix digests."""
import json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pyarrow.parquet as pq
from stimuli import pin,wiki
from graph import LUT
plan=json.loads(Path('PREREGISTRATION.json').read_text())
path=Path(sys.argv[1])/'test-00000-of-00001.parquet'
if pin(path.read_bytes())!=plan['parquet_sha256']['test']:
    raise ValueError('parquet digest')
data='\n'.join(t for t in pq.read_table(path,columns=['text']).column(0).to_pylist() if t.strip()).encode()
features={}
prefixes={}
for s in plan['seeds']:
    sizes=plan['expected_corpus']['sizes']
    _,rows=wiki(s,8192,plan,sizes,dict(train=b' '*sizes['train'],validation=b' '*sizes['validation'],test=data))
    raw=rows['test']
    if pin(raw)!=plan['expected_corpus']['windows'][f'8192/{s}']['test']:
        raise ValueError('window digest')
    code=LUT[raw]
    # Suppress text. Preserve only class representatives and opaque operands.
    features[str(s)]=np.where((code==1)|(code==2),raw,np.array([0,128,48,97,32,33],dtype='u1')[code])
    prefixes[s]={b:pin(raw[np.arange(b)%64,:8192]) for b in plan['batches']}
np.savez_compressed('WIKI_CLASSES.npz',**features)
Path('PREFIXES.json').write_text(json.dumps(prefixes,indent=2)+'\n')
