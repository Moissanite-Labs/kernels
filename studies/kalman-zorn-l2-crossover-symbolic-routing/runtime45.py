"""Direct NVML telemetry for a single visible RTX 3080. CPU mode has no board calls."""
import ctypes as ct
import math
import resource
import threading
import time

import torch

from spec45 import (GPU_RSS_KIB, CPU_RSS_KIB, BOARD_LIMIT as LIMIT, ALLOC_LIMIT,
                    STEPS, WARM, WINDOW, BATCHES, ARMS, GPU, require)

now = time.perf_counter
DEADLINE = 293.0


def energy(samples, start, end, tokens):
    """Trapezoids with the first and last in-window power extended to the edges."""
    require(tokens > 0 and end > start, 'invalid measurement window')
    points = [(t, w) for t, w, _ in samples if start <= t <= end]
    require(len(points) >= 50, 'insufficient power coverage')
    require(all(0 < w < 1000 for _, w in points)
            and all(a[0] < b[0] for a, b in zip(points, points[1:])), 'bad power samples')
    series = [(start, points[0][1]), *points, (end, points[-1][1])]
    pairs = list(zip(series, series[1:]))
    gap = max(b-a for (a, _), (b, _) in pairs)
    require(gap < 0.40, 'power sample gap')
    joules = sum((b-a)*(w+v)*0.5 for (a, w), (b, v) in pairs)
    require(math.isfinite(joules) and joules > 0, 'invalid integrated energy')
    return dict(power_changes=sum(a[1]!=b[1] for a,b in zip(points, points[1:])),
                power_samples=len(points), max_sample_gap_s=gap, nvml_avg_power_w=joules/(end-start),
                peak_sampled_board_bytes=max(b for t, _, b in samples if start <= t <= end),
                energy_j_per_tok=joules/tokens, energy_tok_per_j=tokens/joules,
                energy_wh_run=joules/3600, tokens=tokens, wall_s=end-start,
                start_s=start, end_s=end)


class _Memory(ct.Structure):
    # Unversioned nvmlDeviceGetMemoryInfo uses nvmlMemory_t.
    _fields_ = [('total', ct.c_ulonglong), ('free', ct.c_ulonglong), ('used', ct.c_ulonglong)]


class Board:
    """Bind the CUDA-visible device by UUID, independent of physical enumeration."""
    def __init__(self, start, props):
        self.name = props.name
        self.uuid = 'GPU-' + str(props.uuid).removeprefix('GPU-')
        self.start = start
        self.samples = []
        self.error = None
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self.poll, daemon=True)
        self.lib = ct.CDLL('libnvidia-ml.so.1')
        self.handle = ct.c_void_p()
        self.call('nvmlInit_v2')
        try:
            self.call('nvmlDeviceGetHandleByUUID', self.uuid.encode('ascii'), ct.byref(self.handle))
            uuid = ct.create_string_buffer(96)
            self.call('nvmlDeviceGetUUID', self.handle, uuid, ct.c_uint(len(uuid)))
            require(uuid.value.decode('ascii').lower() == self.uuid.lower(), 'NVML UUID mismatch')
            self.sample()
            self.worker.start()
        except BaseException:
            self.call('nvmlShutdown')
            raise

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f'{name} failed with NVML status {status}')

    def sample(self):
        milliwatts, memory = ct.c_uint(), _Memory()
        self.call('nvmlDeviceGetPowerUsage', self.handle, ct.byref(milliwatts))
        stamp = now()-self.start
        self.call('nvmlDeviceGetMemoryInfo', self.handle, ct.byref(memory))
        watts = milliwatts.value * 1e-3
        require(0 < watts < 1000 and 0 < memory.used < LIMIT, 'NVML power or board VRAM limit')
        self.samples.append((stamp, watts, memory.used))

    def poll(self):
        try:
            while not self.stop.wait(0.010):
                self.sample()
        except Exception as exc:
            self.error = str(exc)

    def close(self):
        if self.stop.is_set():
            return
        self.stop.set()
        self.worker.join()
        try:
            require(self.error is None, self.error)
            self.sample()
        finally:
            self.call('nvmlShutdown')


class Run:
    def __init__(self, gpu, start):
        self.gpu, self.start = gpu, start
        self.device = 'cuda' if gpu else 'cpu'
        self.tokens = 0
        self.peak, self.reserved = 0, 0
        self.meter = None
        if gpu:
            require(torch.cuda.device_count() == 1, 'expose exactly one GPU')
            props = torch.cuda.get_device_properties(0)
            require(props.name == GPU and
                    (props.major, props.minor) == (8, 6) and
                    7.5 <= props.total_memory/2**30 <= 8.1, 'expected 8 GiB RTX 3080 Laptop SM86')
            self.hardware = dict(name=props.name, sm=[props.major, props.minor],
                                 memory_bytes=props.total_memory, l2_bytes=props.L2_cache_size)
            require(props.L2_cache_size > 0, 'missing L2 capacity')
            torch.cuda.reset_peak_memory_stats()
            self.meter = Board(start, props)
            try:
                self.cap = min(ALLOC_LIMIT, LIMIT-self.meter.samples[0][2]-128*1024**2)
                require(self.cap > 0, 'board headroom')
                torch.cuda.set_per_process_memory_fraction(self.cap/props.total_memory, 0)
            except BaseException:
                self.meter.close()
                raise

    def sync(self):
        if self.gpu:
            torch.cuda.synchronize()

    def check(self):
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < (GPU_RSS_KIB if self.gpu else CPU_RSS_KIB), "host RSS cap")
        if self.gpu:
            self.peak = max(self.peak, torch.cuda.max_memory_allocated())
            self.reserved = max(self.reserved, torch.cuda.max_memory_reserved())
            require(max(self.reserved, self.peak) <= self.cap, 'allocator VRAM limit')
            require(now()-self.start < DEADLINE, 'Door 45 suite deadline')
            require(self.meter.error is None, self.meter.error)

    def finish(self):
        if not self.gpu:
            return dict(nvml_avg_power_w=None, energy_j_per_tok=None, energy_tok_per_j=None,
                        energy_wh_run=None, wall_s=None, peak_allocated_bytes=None,
                        exit_allocated_bytes=None, power_samples=0)
        try:
            self.sync()
            self.check()
            before_clear = torch.cuda.memory_allocated()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            self.sync()
        finally:
            self.meter.close()
        self.check()
        samples = self.meter.samples
        return dict(suite_joules=energy(samples, samples[0][0], samples[-1][0], 1)['energy_j_per_tok'],
                    suite_wall_s=now()-self.start, hardware=self.hardware, power_source='NVML', uuid=self.meter.uuid,
                    allocator_cap_bytes=self.cap, power_samples=len(samples),
                    raw_s_w_bytes=samples, peak_sampled_board_bytes=max(x[2] for x in samples),
                    peak_allocated_bytes=self.peak, peak_reserved_bytes=self.reserved,
                    before_workspace_clear_bytes=before_clear,
                    exit_allocated_bytes=torch.cuda.memory_allocated())


def orders(index):
    k = index % len(ARMS)
    first = ARMS[k:]+ARMS[:k]
    return first, first[::-1]


def measure(run, graphs, index, d):
    """Wall time includes graph launch and synchronization. No per-token host ops."""
    rows = {arm:[] for arm in ARMS}
    for order in orders(index):
        for arm in order:
            replay = graphs[arm].replay
            repeats = BATCHES[d]
            run.sync()
            warm = now()-run.start
            while now()-run.start-warm < WARM:
                for _ in range(repeats):
                    replay()
                run.sync()
            run.check()
            start, count = now()-run.start, 0
            while True:
                for _ in range(repeats):
                    replay()
                run.sync()
                count += repeats
                end = now()-run.start
                if end-start >= WINDOW:
                    break
            # Flush any in-flight reading timestamped before the final sync.
            while run.meter.samples[-1][0] <= end:
                run.check()
                require(now()-run.start-end < .4, 'NVML end fence')
                time.sleep(.001)
            samples = energy(run.meter.samples.copy(), start, end, count*STEPS)
            rows[arm].append(dict(**samples, replays=count, tok_s=count*STEPS/(end-start),
                                  warm_start_s=warm))
            run.check()
    return rows


def summarize(rows, trace, index, last, d):
    require(set(rows) == set(ARMS) and all(len(v) == 2 for v in rows.values()), 'window grid')
    for trial, order in enumerate(orders(index)):
        for arm in order:
            item = rows[arm][trial]
            start, end, warm = item['start_s'], item['end_s'], item['warm_start_s']
            count = item['replays']
            require(type(count) is int and count > 0 and count % BATCHES[d] == 0
                    and last <= warm and start-warm >= WARM
                    and end-start >= WINDOW and end <= trace[-1][0], 'window boundaries')
            points = energy(trace, start, end, count*STEPS)
            require(item == dict(**points, replays=count, tok_s=count*STEPS/(end-start),
                                 warm_start_s=warm), 'energy or throughput replay')
            last = end
    summary = {}
    for arm, windows in rows.items():
        tokens = sum(w['tokens'] for w in windows)
        secs = sum(w['wall_s'] for w in windows)
        joules = sum(w['energy_wh_run']*3600 for w in windows)
        summary[arm] = dict(tok_s=tokens/secs, tok_j=tokens/joules, tokens=tokens,
                            nvml_avg_power_w=joules/secs, energy_j_per_tok=joules/tokens,
                            energy_tok_per_j=tokens/joules, energy_wh_run=joules/3600,
                            power_samples=sum(w['power_samples'] for w in windows),
                            power_changes=sum(w['power_changes'] for w in windows),
                            peak_sampled_board_bytes=max(w['peak_sampled_board_bytes'] for w in windows))
    return summary, last
