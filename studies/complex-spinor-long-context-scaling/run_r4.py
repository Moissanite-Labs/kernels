"""Run exactly the three isolated CPU audit variants, comparing raw output."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
outdir = root/'r4'
outdir.mkdir(exist_ok=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
rows = []
outputs = []
for name, flags in [('isolated','-I -B'),('optimized','-I -O -B'),('warnings','-I -B -W error')]:
    result = subprocess.run([sys.executable,*flags.split(),'verify_audit.py'],
                            cwd=root,env=env,capture_output=True,check=False)
    if result.returncode or result.stderr:
        raise RuntimeError(result.stderr.decode())
    data = result.stdout
    outputs.append(data)
    (outdir/(name+'.stdout')).write_bytes(data)
    rows.append(dict(name=name,flags=flags,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
if len(set(outputs)) != 1:
    raise RuntimeError('R4 stdout mismatch')
(root/'R4.json').write_text(json.dumps(dict(identical=True, runs=rows),indent=2)+'\n')
print(outputs[0].decode().strip())
print('R4 identical', rows[0]['sha256'])
