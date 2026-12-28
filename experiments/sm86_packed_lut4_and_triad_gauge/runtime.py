"""Guarded device runner. NVML via driver CLI, energy by midpoint integration."""
import csv
import ctypes as c
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import traceback
from time import perf_counter as now

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import torch


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def save(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class Meter:
    def __init__(self):
        self.samples = []
        self.proc = subprocess.Popen(['nvidia-smi', '-i', '0',
            '--query-gpu=power.draw,memory.used', '--format=csv,noheader,nounits',
            '-lms', '25'], stdout=subprocess.PIPE, text=True)
        self.reader = threading.Thread(target=self.poll, daemon=True)
        self.reader.start()

    def poll(self):
        for line in self.proc.stdout:
            w, m = line.split(',')
            self.samples.append((now(), float(w), int(m)))
            if int(m) >= 5400:
                os.kill(os.getpid(), signal.SIGINT)
                return

    def close(self):
        self.proc.terminate()
        self.proc.wait(timeout=5)
        self.reader.join()
        self.proc.stdout.close()

    def window(self, start, end, units):
        rows = [r for r in self.samples if start <= r[0] <= end]
        check(len(rows) >= 2 and units > 0, 'missing telemetry')
        edges = [start] + [(a[0]+b[0])/2 for a,b in zip(rows,rows[1:])] + [end]
        j = sum(w*(b-a) for (_,w,_),a,b in zip(rows,edges,edges[1:]))
        return dict(start=start, end=end, seconds=end-start, samples=len(rows),
                    units=units, nvml_avg_power_w=j/(end-start), energy_wh_run=j/3600,
                    energy_j_per_tok=j/units, energy_tok_per_j=units/j,
                    energy_mj_per_vec=1000*j/units, board_peak_mib=max(r[2] for r in rows))


def original(meter, lib):
    rows, intervals = [], []
    callback = c.CFUNCTYPE(None,c.c_char_p,c.c_int,c.c_double,c.c_double,c.c_double,c.c_size_t)

    @callback
    def report(desc,n,us,e32,e64,size):
        intervals.append((now(),desc.decode(),n,us,e32,e64,size))

    check(c.CDLL(lib).original(report) == 0, 'original parity')
    check(len(intervals)==36, 'fixture count')
    for (start,*_), (end,name,n,us,e32,e64,size) in zip(intervals[::2],intervals[1::2]):
        count = int(name.split('batch=')[1]) if 'batch=' in name else 96
        rows.append(dict(case=name, us=us, launches=n, abs_fp32=e32, abs_fp64=e64,
                         GB_s=size/us/1000, **meter.window(start,end,n*count)))
        print(name, us, e32, e64, flush=True)
    save('original.csv', rows)
    return sum(r['units'] for r in rows)


def execute(name, lib):
    check(os.environ.get('KERNEL_BENCH_GUARD')=='1', 'resource guard required')
    meter = Meter()
    start = now()
    info = dict(torch=str(torch.__version__), cuda=torch.version.cuda)
    units = 0
    try:
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(.48)
        props = torch.cuda.get_device_properties(0)
        info.update(name=props.name, sm=10*props.major+props.minor, memory=props.total_memory)
        check('3080 Laptop' in props.name and info['sm']==86 and torch.version.cuda=='13.2',
              'unexpected hardware or runtime')
        torch.set_float32_matmul_precision('highest')
        torch.manual_seed(42)
        if name=='original':
            units = original(meter,lib)
        else:
            units = __import__(name).run(meter,lib)
        torch.cuda.synchronize()
    except BaseException as exc:
        traceback.print_exception(exc)
        traceback.clear_frames(exc.__traceback__)
        exc.__traceback__ = None
        raise
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        info.update(final_allocated_bytes=torch.cuda.memory_allocated(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated())
        end = now()
        meter.close()
        if meter.samples:
            save(name+'_power.csv', [dict(time=t,power_w=w,mib=m) for t,w,m in meter.samples])
        if units:
            info.update(meter.window(start,end,units))
        print(info,flush=True)
        Path(name+'_device.json').write_text(json.dumps(info,allow_nan=False,indent=2)+'\n')
        check(info['final_allocated_bytes']==0 and max(m for _,_,m in meter.samples)<=5632,
              'device teardown')


if __name__=='__main__':
    if sys.argv[1:] != ['--check']:
        execute(*sys.argv[1:])
