"""One guarded campaign. Check the seal and host before importing the GPU stack."""
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'results'
MIB = 1 << 20


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plan():
    if (os.getenv('RESOURCE_GUARD_ACTIVE') != '1'
            or os.getenv('POOL_NAME') != 'heavy'
            or os.getenv('PYTORCH_CUDA_ALLOC_CONF') != 'expandable_segments:True'
            or not sys.flags.isolated or not sys.flags.dont_write_bytecode
            or Path(sys.prefix) != Path.home() / '.venvs/gpu'):
        raise SystemExit('Run via run_guarded.sh only')
    plan = ROOT / 'PREREGISTRATION.json'
    seal = digest(plan)
    if (ROOT / 'PREREGISTRATION.sha256').read_text().split() != [seal, plan.name]:
        raise SystemExit('Invalid preregistration seal')
    conf = json.loads(plan.read_text())
    for file, expected in conf['files'].items():
        if digest(ROOT / file) != expected:
            raise SystemExit('Input changed: ' + file)
    return conf, seal


def save(path, item):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(item, sort_keys=True, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


class Meter:
    """Poll NVML in a background thread, bracket the synchronized training section."""
    def __init__(self, handle):
        self.handle = handle
        self.samples = []
        self.fail = None
        self.done = threading.Event()
        self.worker = threading.Thread(target=self.poll, daemon=True)
        self.t0 = self.t1 = None

    def read(self):
        power = nv.nvmlDeviceGetPowerUsage(self.handle)
        used = nv.nvmlDeviceGetMemoryInfo(self.handle).used
        return time.perf_counter(), power, used

    def poll(self):
        try:
            while not self.done.wait(.05):
                self.samples.append(self.read())
        except Exception as exc:
            self.fail = str(exc)

    def start(self):
        torch.cuda.synchronize()
        _, mw, used = self.read()
        self.t0 = time.perf_counter()
        self.samples.append((self.t0, mw, used))
        return self.t0

    def stop(self):
        torch.cuda.synchronize()
        self.t1 = time.perf_counter()
        _, mw, used = self.read()
        self.samples.append((self.t1, mw, used))
        return self.t1 - self.t0

    def stats(self, tokens):
        if self.fail:
            raise RuntimeError(self.fail)
        s = sorted((t - self.t0, p, u) for t, p, u in self.samples if self.t0 <= t <= self.t1)
        joules = sum((b[0]-a[0])*(a[1]+b[1])/2000 for a, b in zip(s, s[1:]))
        return dict(samples=s, nvml_samples=len(s), nvml_avg_power_w=joules/(self.t1-self.t0),
                    energy_j_per_tok=joules/tokens, energy_tok_per_j=tokens/joules,
                    energy_wh_run=joules/3600, nvml_peak_used_mib=max(x[2] for x in self.samples)/MIB)


def cleanup():
    torch.cuda.synchronize()
    gc.collect()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated(0)


def single(spec, corpus, handle):
    meter = Meter(handle)
    torch.cuda.reset_peak_memory_stats(0)
    meter.worker.start()
    seed, sec = spec['seed'], spec['seconds']
    try:
        if spec['regime'] == 'A':
            metrics = byte_a.run(seed, spec['arm'], sec, meter, corpus)
        elif spec['regime'] == 'B':
            metrics = group_b.run(seed, spec['arm'], spec['added'], sec, meter)
        else:
            metrics = memory_c.run(seed, spec['method'], spec['width'], sec, meter)
        torch.cuda.synchronize()
        meter.samples.append(meter.read())
    finally:
        meter.done.set()
        meter.worker.join()
    metrics.update(meter.stats(metrics['tokens']))
    metrics.update(peak_mib=torch.cuda.max_memory_allocated(0)/MIB,
                   reserved_mib=torch.cuda.max_memory_reserved(0)/MIB)
    if max(metrics[k] for k in ('peak_mib', 'reserved_mib', 'nvml_peak_used_mib')) >= 5632:
        raise RuntimeError('VRAM ceiling violated')
    return {**spec, **metrics}


def campaign(plan, seal, started):
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    name = nv.nvmlDeviceGetName(handle)
    if 'RTX 3080' not in name or nv.nvmlDeviceGetMemoryInfo(handle).total != 8192*MIB:
        raise RuntimeError('Wrong hardware')
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.70, 0)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    if torch.cuda.get_device_name(0) != name:
        raise RuntimeError('Mismatched NVML device')
    corpus = Path(plan['A']['corpus']).read_bytes()
    meta = dict(device=name, driver=nv.nvmlSystemGetDriverVersion(), torch=torch.__version__,
                cuda=torch.version.cuda, fraction=.70, plan_sha256=seal, start_unix=time.time())
    print(json.dumps(meta), flush=True)
    save(OUTPUT/'device.json', meta)
    for i, spec in enumerate(plan['runs'], 1):
        path = OUTPUT/'raw'/(spec['id'] + '.json')
        print(f"[{i}/57] {spec['id']}", flush=True)
        row = single(spec, corpus, handle)
        row.update(plan_sha256=seal, end_unix=time.time())
        row['remaining_bytes'] = cleanup()
        save(path, row)
        print({k: row[k] for k in ('steps','train_seconds','bpb','acc32','recall','nvml_avg_power_w',
                                   'peak_mib','remaining_bytes') if k in row}, flush=True)
    save(OUTPUT/'STAGE1_VERDICT.json', dict(completed=len(plan['runs']), elapsed=time.perf_counter()-started,
                                             plan_sha256=seal))


if __name__ == '__main__':
    started = time.perf_counter()
    config, signature = load_plan()
    (OUTPUT/'raw').mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(ROOT / '.deps'), str(ROOT)]
    import pynvml as nv
    import torch
    import byte_a
    import group_b
    import memory_c
    nv.nvmlInit()
    try:
        campaign(config, signature, started)
    finally:
        nv.nvmlShutdown()
        if torch.cuda.is_initialized():
            remaining = cleanup()
            result = dict(allocated_bytes=remaining, ooms=torch.cuda.memory_stats(0).get('num_ooms', 0),
                          elapsed=time.perf_counter()-started, plan_sha256=signature)
            save(OUTPUT/'teardown.json', result)
            print(json.dumps(result), flush=True)
            if remaining or result['ooms']:
                raise RuntimeError('Unclean CUDA exit')
