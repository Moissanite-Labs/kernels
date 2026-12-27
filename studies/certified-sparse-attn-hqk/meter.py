"""NVML board power sampled against the synchronized graph replay interval."""

import ctypes as C
import threading
import time

import torch

DISCLAIMER = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
clock = time.monotonic


class Power:
    def __init__(self):
        self.lib = C.CDLL("libnvidia-ml.so.1")
        self.device = C.c_void_p()
        self.call("nvmlInit_v2")
        self.call("nvmlDeviceGetHandleByIndex_v2", 0, C.byref(self.device))
        self.done = threading.Event()
        self.ready = threading.Event()
        self.points = []

    def call(self, name, *args):
        if getattr(self.lib, name)(*args):
            raise RuntimeError(name)

    def sample(self):
        watts = C.c_uint()
        target = clock()
        while True:
            self.call("nvmlDeviceGetPowerUsage", self.device, C.byref(watts))
            self.points.append((clock(), watts.value / 1000))
            self.ready.set()
            if self.done.is_set():
                break
            target += 0.010
            time.sleep(max(0, target - clock()))

    def __enter__(self):
        self.worker = threading.Thread(target=self.sample)
        self.worker.start()
        if not self.ready.wait(5):
            self.done.set()
            raise RuntimeError("NVML startup")
        return self

    def __exit__(self, *args):
        self.done.set()
        self.worker.join()
        self.call("nvmlShutdown")

    def integrate(self, start, stop, steps):
        pts = self.points
        if not (pts[0][0] <= start < stop <= pts[-1][0] and all(0 < w < 500 for _, w in pts)):
            raise RuntimeError("NVML coverage")
        energy = 0.0
        for (a, x), (b, y) in zip(pts, pts[1:]):
            l, r = max(a, start), min(b, stop)
            if l < r:
                energy += (r - l) * (x + (y - x) * ((l + r) * 0.5 - a) / (b - a))
        dt = stop - start
        hz = (len(pts) - 1) / (pts[-1][0] - pts[0][0])
        if not 97 < hz < 103:
            raise RuntimeError(f"NVML rate {hz}")
        return dict(
            max_gap_ms=1000 * max(b[0] - a[0] for a, b in zip(pts, pts[1:])),
            steps=steps,
            energy_ms_per_step=dt * 1000 / steps,
            nvml_avg_power_w=energy / dt,
            energy_j_per_step=energy / steps,
            sample_hz=hz,
            disclaimer=DISCLAIMER,
            seconds=dt,
            nvml_samples_s_w=[[round(t - start, 7), p] for t, p in pts],
        )


def measure(fn, per_graph=1, warm=1.1, seconds=1.3):
    """Host time includes launch and completion. Each graph runs per_graph layers."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            keepalive = fn()

        def replay(n):
            for _ in range(n):
                graph.replay()
            stream.synchronize()

        replay(8)
        a = clock()
        replay(64)
        batch = max(1, min(4096, round(0.04 * 64 / (clock() - a))))
        while clock() - a < warm:
            replay(batch)
        with Power() as power:
            start = clock()
            iters = 0
            while clock() - start < seconds:
                replay(batch)
                iters += batch
            stop = clock()
        del keepalive
    return power.integrate(start, stop, iters * per_graph)
