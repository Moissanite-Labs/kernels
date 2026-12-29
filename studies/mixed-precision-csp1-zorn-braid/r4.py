"""Run stages serially. Reject warnings, assertions, resource excess and receipt drift."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
OUT = ROOT/'verification'
OUT.mkdir(exist_ok=True)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def save(path, data):
    if path.exists() and (ROOT/'SHA256SUMS').is_file():
        require(path.read_bytes()==data, 'regenerated receipt differs '+path.name)
    else:
        path.write_bytes(data)


def run():
    for f in ROOT.glob('*.py'):
        require(not any(isinstance(n,ast.Assert) for n in ast.walk(ast.parse(f.read_text()))), f.name)
    modes = (['-I','-B'],['-I','-O','-B'],['-I','-B','-W','error'])
    cases = [('cpu',['verify_cpu.py']), ('interpreter',['verify_kernels.py']),
             ('sm86',['verify_kernels.py','--offline-sm86']),
             ('smoke',['run_gpu_bench.py','--device','cpu','--smoke']),
             ('audit',['audit.py'])]
    receipts = {}
    for name, args in cases:
        values = []
        for flags in modes:
            env = os.environ.copy()
            env.pop('TRITON_INTERPRET',None)
            if name=='interpreter':
                env['TRITON_INTERPRET']='1'
            start = time.perf_counter()
            with TemporaryDirectory() as tmp:
                env['TRITON_CACHE_DIR']=tmp
                p = subprocess.run([sys.executable,*flags,*args],env=env,
                                   stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            if p.stderr or p.returncode:
                sys.stderr.buffer.write(p.stderr)
                sys.stderr.buffer.write(p.stdout[:1000])
                raise RuntimeError(f'R4 {name} {flags}')
            data = (OUT/'CPU_SMOKE.json').read_bytes() if name=='smoke' else p.stdout
            row = json.loads(data)
            require(row.get('result')=='PASS' or row.get('verdict')=='CPU_SMOKE_ONLY'
                    or row.get('replay') is True, 'missing PASS')
            require(row.get('cuda_initialized',False) is False, 'unexpected CUDA')
            values.append(data)
            peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            require(peak+resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 2**21, 'RSS')
            print(name, *flags, 'PASS',round(time.perf_counter()-start,2),'s',
                  'max_child_KiB',peak,flush=True)
        require(len(set(values))==1, 'R4 output drift '+name)
        if name!='smoke':
            save(OUT/(name+'.json'), values[0])
        receipts[name] = dict(sha256=hashlib.sha256(values[0]).hexdigest(), passes=3)
    data = dict(modes=modes, stages=receipts, result='PASS', cuda_visible_devices='',
                bare_assertions=0, manifest=hashlib.sha256(Path('PREREG_SHA256SUMS').read_bytes()).hexdigest())
    save(OUT/'R4.json', (json.dumps(data,indent=2,sort_keys=True)+'\n').encode())
    print('R4 3/3 PASS',flush=True)


if __name__ == '__main__':
    run()
