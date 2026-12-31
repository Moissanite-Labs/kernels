"""Supplementary read-only trace for a CPU calculation starting at pre-argmax logits."""
from pathlib import Path
s=Path('nl5_spanconf.cu').read_text()
if s.count('mode==7?21:5')!=1 or s.count('z[31]=0.f;')!=1: raise RuntimeError('trace points')
s=s.replace('mode==7?21:5','mode==7?93:5').replace('z[31]=0.f;','z[31]=s.n; for(int k=0;k<6*s.n;k++) z[32+k]=s.logits[k];')
Path('build/instrument.cu').write_text(s)
