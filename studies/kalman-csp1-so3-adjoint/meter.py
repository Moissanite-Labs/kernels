"""Direct NVML telemetry for a single visible RTX 3080. CPU mode has no board calls."""
import ctypes as ct
import math
import threading
import time

import torch

from data import require

now = time.perf_counter
LIMIT = 6 * 1024**3
ALLOC_LIMIT = 5 * 1024**3
DEADLINE = 340.0
DEVICES = ('NVIDIA GeForce RTX 3080', 'GeForce RTX 3080',
           'NVIDIA GeForce RTX 3080 Laptop GPU', 'GeForce RTX 3080 Laptop GPU')


def energy(samples, start, end, tokens):
    """Trapezoids with the first and last in-window power extended to the edges."""
    require(tokens > 0 and end > start, 'invalid measurement window')
    points = [(t, w) for t, w, _ in samples if start <= t <= end]
    require(len(points) >= 5, 'insufficient power coverage')
    require(all(0 < w < 1000 for _, w in points)
            and all(a[0] < b[0] for a, b in zip(points, points[1:])), 'bad power samples')
    series = [(start, points[0][1]), *points, (end, points[-1][1])]
    pairs = list(zip(series, series[1:]))
    gap = max(b-a for (a, _), (b, _) in pairs)
    require(gap < 0.40, 'power sample gap')
    joules = sum((b-a)*(w+v)*0.5 for (a, w), (b, v) in pairs)
    require(math.isfinite(joules) and joules > 0, 'invalid integrated energy')
    return dict(power_samples=len(points), max_sample_gap_s=gap, nvml_avg_power_w=joules/(end-start),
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
            while not self.stop.wait(0.025):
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
            require(props.name in DEVICES, 'requires an RTX 3080')
            torch.cuda.set_per_process_memory_fraction(min(1., ALLOC_LIMIT/props.total_memory), 0)
            torch.cuda.reset_peak_memory_stats()
            self.meter = Board(start, props)

    def sync(self):
        if self.gpu:
            torch.cuda.synchronize()

    def check(self):
        if self.gpu:
            self.peak = max(self.peak, torch.cuda.max_memory_allocated())
            self.reserved = max(self.reserved, torch.cuda.max_memory_reserved())
            require(max(self.reserved, self.peak) <= ALLOC_LIMIT, 'allocator VRAM limit')
            require(now()-self.start < DEADLINE, 'suite deadline')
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
        return dict(**energy(samples, samples[0][0], samples[-1][0], self.tokens),
                    suite_wall_s=now()-self.start, power_source='NVML', uuid=self.meter.uuid,
                    raw_s_w_bytes=samples, peak_sampled_board_bytes=max(x[2] for x in samples),
                    peak_allocated_bytes=self.peak, peak_reserved_bytes=self.reserved,
                    before_workspace_clear_bytes=before_clear,
                    exit_allocated_bytes=torch.cuda.memory_allocated())
