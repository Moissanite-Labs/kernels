"""Optional independent offline PyArrow check. The portable audit uses its sealed hashes."""
import hashlib
import json
from pathlib import Path
import random
import sys

import pyarrow.parquet as pq

root = Path(__file__).resolve().parent
plan = json.loads((root/'PREREGISTRATION.json').read_text())
if len(sys.argv) != 2:
    raise SystemExit('supply the local wikitext-2-raw-v1 directory')
source = Path(sys.argv[1])
splits = {}
for split, expected in plan['parquet_sha256'].items():
    path = source / f'{split}-00000-of-00001.parquet'
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(split)
    strings = [r['text'] for r in pq.read_table(path, columns=['text']).to_pylist()]
    splits[split] = '\n'.join(filter(str.strip, strings)).encode('utf-8')
out = dict(sizes={k:len(b) for k,b in splits.items()},
           corpus={k:hashlib.sha256(b).hexdigest() for k,b in splits.items()}, windows={})
for t in plan['lengths']:
    for s in plan['seeds']:
        rng = random.Random(1000*s+t)
        windows = {}
        for split, count in zip(('train','validation','test'), (128*8192//t, 32, 64)):
            h = hashlib.sha256()
            data = splits[split]
            for _ in range(count):
                start = rng.randrange(len(data)-t)
                h.update(data[start:start+t+1])
            windows[split] = h.hexdigest()
        out['windows'][f'{t}/{s}'] = windows
print(json.dumps(out, sort_keys=True, indent=2))
