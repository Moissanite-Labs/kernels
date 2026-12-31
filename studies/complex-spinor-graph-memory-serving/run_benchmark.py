"""Entry point for ./guard.sh. Record measurements, sources and cleanup."""
import bisect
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


require(os.environ.get('ALETHEIA_RESOURCE_GUARD_ACTIVE') == '1' and
        os.environ.get('ALETHEIA_RESOURCE_GUARD_LOCK') and sys.flags.isolated and
        sys.dont_write_bytecode and os.environ.get('CUDA_VISIBLE_DEVICES') == '0' and
        os.environ.get('HF_HUB_OFFLINE') == '1' and
        os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True', 'use ./guard.sh')
PLAN = json.loads(Path('PREREGISTRATION.json').read_text())
require(sha('PREREGISTRATION.json') == '4007f69e900442d8205da7830269fa98d329ca93982988c396d975407031280e', 'plan pin')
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


def interrupted(*args):
    raise InterruptedError('worker interrupted')


def main():
    tag = sys.argv[1]
    name = Path(tag).name.split('.')[0]
    module = dict(P='phase',W='wiki',Q='retrieval',D='decode',L='limit')[name[0]]
    files = ['guard.sh','run_benchmark.py','kernel_scan.py','models.py','stimuli.py',module+'.py']
    if module!='phase':
        files.extend(['graph.py','detectors.json'])
    if module in ('limit','decode'):
        files.extend(['serving.py','online.py'])
    if module=='retrieval':
        files.append('prompts.py')
    require(all(sha(f)==h for f,h in PLAN['inherited'].items()),'source pins')
    meta = dict(tag=tag,started=time.time_ns(),plan=sha('PREREGISTRATION.json'),
                sealed=Path('PREREGISTRATION.sha256').stat().st_mtime_ns,
                source={f:sha(f) for f in files},torch=str(torch.__version__),
                triton=triton.__version__,guarded=True,nvml_binding=sha(nv.__file__),
                state='started')
    signal.signal(signal.SIGTERM,interrupted)
    write(tag+'.run.json',meta)
    board = None
    try:
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_device(0)
        torch.empty(1,device='cuda')
        meta.update(device=torch.cuda.get_device_name(),sm=torch.cuda.get_device_capability(),
                    device_bytes=torch.cuda.get_device_properties(0).total_memory)
        require('RTX 3080' in meta['device'] and 7.5 <= meta['device_bytes']/2**30 <= 8.1,'device')
        board = Meter()
        result = __import__(module).run(name,PLAN,board)
        torch.cuda.synchronize()
        write('raw/'+name+'.json',result)
        meta.update(state='ok',result=sha('raw/'+name+'.json'))
    except BaseException as exc:
        meta.update(state='failed',error=traceback.format_exc().replace(str(Path.home()),'~'))
        print(meta['error'])
        traceback.clear_frames(exc.__traceback__)
    finally:
        try:
            if board:
                write(tag+'.power.json',board.finish())
                meta.update(power=sha(tag+'.power.json'))
        finally:
            if torch.cuda.is_initialized():
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                meta.update(peak_since_reset=torch.cuda.max_memory_allocated(),
                            cleanup_bytes=torch.cuda.memory_allocated())
            meta.update(ended=time.time_ns(),compiled=COMPILED)
            write(tag+'.run.json',meta)
            print({k:v for k,v in meta.items() if k not in ('error','compiled','source')})
    require(meta.get('cleanup_bytes')==0 and meta['state']=='ok','worker failed')


if __name__=='__main__':
    main()
