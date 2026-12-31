"""Run the isolated CPU audit variants for both verification scripts."""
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
scripts = [('verify_audit.py', ''), ('mutations.py', 'mutations_')]
variants = [('isolated', '-I -B'), ('optimized', '-I -O -B'), ('warnings', '-I -B -W error')]
report = {'identical': True, 'scripts': {}}
for script, prefix in scripts:
    runs = []
    outputs = []
    for name, flags in variants:
        result = subprocess.run([sys.executable, *flags.split(), script],
                                cwd=root, env=env, capture_output=True, check=False)
        if result.returncode or result.stderr:
            raise RuntimeError(result.stderr.decode())
        data = result.stdout
        outputs.append(data)
        (outdir/(prefix+name+'.stdout')).write_bytes(data)
        runs.append(dict(name=name, flags=flags, bytes=len(data),
                         sha256=hashlib.sha256(data).hexdigest()))
    if len(set(outputs)) != 1:
        raise RuntimeError('R4 stdout mismatch ' + script)
    report['scripts'][script] = dict(runs=runs)
(root/'R4.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
for script, _ in scripts:
    runs = report['scripts'][script]['runs']
    print(script, 'R4 identical', runs[0]['sha256'])
