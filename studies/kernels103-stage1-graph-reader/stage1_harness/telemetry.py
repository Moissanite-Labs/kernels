"""Board-wide NVML trapezoids. Optional external whole-system cumulative microjoules."""
import ctypes as ct
import threading
import time


def integrate(samples):
    area = 0
    if len(samples) < 2:
        raise ValueError("missing board samples")
    for (a, p), (b, q) in zip(samples, samples[1:]):
        if b <= a or min(p, q) <= 0:
            raise ValueError("power samples")
        area += (b-a)*(p+q)
    return area  # twice the energy in pJ


class Board:
    def __init__(self):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.handle = ct.c_void_p()
        self.call("nvmlInit_v2")
        self.call("nvmlDeviceGetHandleByIndex_v2", 0, ct.byref(self.handle))
        name = ct.create_string_buffer(128)
        self.call("nvmlDeviceGetName", self.handle, name, 128)
        self.name = name.value.decode()
        count = ct.c_uint()
        self.call("nvmlDeviceGetCount_v2", ct.byref(count))
        if count.value != 1 or "RTX 3080" not in self.name:
            raise RuntimeError("expected the single RTX 3080 board")
        # An occupied compute board must not be used.
        count.value = 0
        self.call("nvmlDeviceGetComputeRunningProcesses_v3", self.handle, ct.byref(count), None)
        if count.value:
            raise RuntimeError("board busy")

    def call(self, fn, *args):
        status = getattr(self.lib, fn)(*args)
        if status:
            raise RuntimeError(f"{fn} returned {status}")

    def power(self):
        mw = ct.c_uint()
        self.call("nvmlDeviceGetPowerUsage", self.handle, ct.byref(mw))
        return mw.value

    def close(self):
        self.call("nvmlShutdown")


class Meter:
    def __init__(self, board=None, system=None):
        self.board = board
        self.system = system
        self.trace = []
        self.stop = threading.Event()
        self.failure = None

    def sample(self):
        mw = self.board.power()
        self.trace.append((time.perf_counter_ns(), mw))

    def poll(self):
        try:
            while not self.stop.wait(0.005):
                self.sample()
        except Exception as exc:
            self.failure = exc

    def __enter__(self):
        if self.system:
            self.before = int(self.system.read_text())
        if self.board:
            self.sample()
            self.thread = threading.Thread(target=self.poll, daemon=True)
            self.thread.start()
        self.start = time.perf_counter_ns()
        return self

    def __exit__(self, *_):
        self.ns = time.perf_counter_ns()-self.start
        if self.board:
            self.stop.set()
            self.thread.join()
            if self.failure:
                raise self.failure
            self.sample()
            self.ns = self.trace[-1][0]-self.trace[0][0]
            self.area = integrate(self.trace)
        if self.system:
            self.uj = int(self.system.read_text())-self.before
            if self.uj <= 0:
                raise ValueError("stale or wrapped system meter")

    def metrics(self, tokens, correct):
        board_j = self.area/2e12 if self.board else None
        system_j = self.uj/1e6 if self.system else None
        return dict(wall_ns=self.ns, **{"tok/s": tokens*1e9/self.ns},
                    nvml_avg_power_w=board_j*1e9/self.ns if self.board else None,
                    board_j=board_j, energy_j_per_correct=board_j/correct if self.board and correct else None,
                    system_j=system_j, system_j_per_correct=system_j/correct if self.system and correct else None,
                    nvml_samples=len(self.trace))
