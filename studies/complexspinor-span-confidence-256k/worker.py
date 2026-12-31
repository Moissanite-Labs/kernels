"""Entry point for ./guard.sh. Record measurements, sources and cleanup."""
import bisect
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def write(file, obj):
    tmp = Path(str(file)+'.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(',', ':'))+'\n')
    tmp.replace(file)


require(os.environ.get('RESOURCE_GUARD_ACTIVE') == '1' and
        os.environ.get('RESOURCE_GUARD_LOCK') and sys.flags.isolated and
        sys.dont_write_bytecode and os.environ.get('CUDA_VISIBLE_DEVICES') == '0' and
        os.environ.get('HF_HUB_OFFLINE') == '1' and
        os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True', 'use ./guard.sh')
PLAN = json.loads(Path('PREREGISTRATION.json').read_text())
require(sha('PREREGISTRATION.json') == Path('PREREGISTRATION.sha256').read_text().split()[0], 'plan pin')
try:
    import pynvml as nv
except ImportError:
    # Local offline fallback for installations with the binding only in the wheel cache.
    for candidate in (Path.home()/'.cache/uv').glob('archive-v*/**/pynvml.py'):
        if sha(candidate) == 'e5adb2fc5764d8c0b4d622ff6ac202c86a45a14be41fcaa9ce442fa62e4e7ad6':
            sys.path.insert(1, str(candidate.parent))
            break
    import pynvml as nv
import torch
import triton
from kernel_scan import COMPILED


class Meter:
    def __init__(self):
        nv.nvmlInit()
        self.gpu = nv.nvmlDeviceGetHandleByIndex(0)
        self.trace = [self.sample()]
        self.errors = []
        self.spans = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.poll,daemon=True)
        self.thread.start()

    def sample(self):
        power = nv.nvmlDeviceGetPowerUsage(self.gpu)
        used = nv.nvmlDeviceGetMemoryInfo(self.gpu).used
        require(power>0 and used>0, 'NVML')
        return [time.monotonic_ns(), power, used]

    def poll(self):
        try:
            while not self.stop.wait(.005):
                self.trace.append(self.sample())
        except BaseException as exc:
            self.errors.append(str(exc))

    def measure(self,key,count,work,reset=None):
        require(key not in self.spans and not self.errors, key)
        spans = []
        duration = 0
        while True:
            if reset is not None:
                reset()
            torch.cuda.synchronize()
            start = self.sample()
            result = work()
            torch.cuda.synchronize()
            end = self.sample()
            spans.append([start,end])
            duration += end[0]-start[0]
            if reset is None or duration >= 1000000000:
                break
        self.spans[key] = dict(tokens=count*len(spans),intervals=spans)
        return result

    def finish(self):
        self.stop.set()
        self.thread.join()
        self.trace.append(self.sample())
        nv.nvmlShutdown()
        require(not self.errors,self.errors)
        times = [r[0] for r in self.trace]
        for data in self.spans.values():
            ns = area = n = 0
            for a,b in data['intervals']:
                points = [a]+self.trace[bisect.bisect_right(times,a[0]):bisect.bisect_left(times,b[0])]+[b]
                ns += b[0]-a[0]
                area += sum((v[0]-u[0])*(v[1]+u[1]) for u,v in zip(points,points[1:]))
                n += len(points)
            sec = ns*1e-9
            j = area/2e12
            data.update(samples=n,seconds=sec,joules=j,nvml_avg_power_w=j/sec,
                        energy_j_per_tok=j/data['tokens'],energy_tok_per_j=data['tokens']/j,
                        energy_wh_run=j/3600)
        return dict(trace=self.trace,meters=self.spans,units=['monotonic_ns','mW','bytes'])



def main():
    label=sys.argv[1]
    module, stage=label.split('_',1)
    require(os.environ['RESOURCE_GUARD_LOCK'].endswith('heavy_model_loader.lock'),'heavy lock')
    require(sha(ROOT/'tools/host_resource_guard.py')==PLAN['guard_sha256'],'guard')
    if module != 'validate':
        from lock import verify_lock
        require(json.loads(Path('TEST_OPEN.json').read_bytes())['lock']==sha('LOCK.json'),'test phase')
        verify_lock()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.73, 0)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    meta=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),triton=triton.__version__,
              lock=Path(os.environ['RESOURCE_GUARD_LOCK']).name,start=time.time_ns(),
              sources={p.name:sha(p) for p in [*ROOT.glob('*.py'),*ROOT.glob('*.cu'),ROOT/'guard.sh']})
    board=Meter()
    try:
        __import__(module).run(stage,PLAN,board)
        torch.cuda.synchronize()
        meta['state']='ok'
    except BaseException as exc:
        traceback.print_exc()
        traceback.clear_frames(exc.__traceback__)
        meta['state']='error'
    finally:
        if board:
            power=board.finish()
            meta['board_peak']=max(s[2] for s in power['trace'])
            write('raw/'+label+'.power.json',power)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        meta.update(peak_bytes=torch.cuda.max_memory_allocated(),cleanup_bytes=torch.cuda.memory_allocated(),end=time.time_ns())
        write('raw/'+label+'.run.json',meta)
        print(label,meta['state'],'cleanup_bytes',meta['cleanup_bytes'],flush=True)
    require(meta['board_peak']<7200*2**20 and meta['cleanup_bytes']==0 and meta['state']=='ok','worker failed')

if __name__=='__main__':
    main()
