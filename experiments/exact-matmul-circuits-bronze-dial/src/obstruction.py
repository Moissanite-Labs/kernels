"""Produce the explicit mod-four parity test for the 47-term seed."""
from pathlib import Path
import sys

f=Path('seeds/at47.fac').read_text().splitlines()
if f[0]!='4 4 4 0 2 47 1 1' or len(f)!=48:
    raise ValueError("seed")
terms=[]
for line in f[1:]:
    if len(line.split())!=48 or set(line.split())-{'0','1'}:
        raise ValueError("row")
    terms.append(tuple(sum(int(a)<<i for i,a in enumerate(line.split()[j:j+16])) for j in [0,16,32]))
ids=list(map(int,Path('results/mod4.rows').read_text().split()))
(Path(sys.argv[1])/'Parity.lean').write_text(Path('src/Parity.in').read_text().replace('TERMS',str(terms)).replace('INDICES',str(ids)))
