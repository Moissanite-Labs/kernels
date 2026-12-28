"""Synchronous power integration over bracketed NVML traces."""

import ctypes as ct
import math
import select
import subprocess
import sys
import threading
import time
from itertools import pairwise
from typing import NamedTuple


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


DISCLAIMER = (
    "Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
ENERGY_STATUS = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
TARGET_HZ = 100
MIN_HZ = 80


class Sample(NamedTuple):
    t: float
    power: float
    temp: float
    active: int
    supported: int
    memory_mib: float
    utilization: int


class Memory(ct.Structure):
    _fields_ = [("version", ct.c_uint)] + [
        (name, ct.c_ulonglong) for name in ("total", "reserved", "free", "used")
    ]


class Utilization(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


class Nvml:
    """Poll the driver in a separate process, independent of the model's GIL."""

    def __init__(self, uuid):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.call("nvmlInit_v2")
        self.h = ct.c_void_p()
        self.call("nvmlDeviceGetHandleByUUID", uuid.encode(), ct.byref(self.h))
        self.mask = self.get("SupportedClocksEventReasons", ct.c_ulonglong).value

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        require(rc == 0, f"{name} returned {rc}")

    def get(self, what, typ, *args):
        value = typ()
        if typ is Memory:
            value.version = ct.sizeof(Memory) | (2 << 24)
        self.call("nvmlDeviceGet" + what, self.h, *args, ct.byref(value))
        return value

    def memory_mib(self):
        m = self.get("MemoryInfo_v2", Memory)
        return m.used / 2**20

    def read(self):
        return Sample(
            time.monotonic(),
            self.get("PowerUsage", ct.c_uint).value / 1000,
            self.get("Temperature", ct.c_uint, 0).value,
            self.get("CurrentClocksEventReasons", ct.c_ulonglong).value,
            self.mask,
            self.memory_mib(),
            self.get("UtilizationRates", Utilization).gpu,
        )

    def close(self):
        self.call("nvmlShutdown")


def poll_board(uuid):
    board = Nvml(uuid)
    try:
        deadline = time.monotonic()
        while True:
            print(*board.read(), flush=True)
            deadline += 1 / TARGET_HZ
            if select.select([sys.stdin], [], [], max(0, deadline - time.monotonic()))[
                0
            ]:
                break
    finally:
        board.close()


class Sampler:
    def __init__(self, gpu):
        self.samples = []
        self.failure = None
        self.source = "NVML"
        # The polling process is a child of the same guarded stage. It can
        # sample while the model loader holds the interpreter lock.
        self.child = subprocess.Popen(
            [sys.executable, "-I", "-B", __file__, gpu],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.thread = threading.Thread(target=self.collect, daemon=True)

    def collect(self):
        try:
            for line in self.child.stdout:
                t, p, c, a, m, v, u = line.split()
                self.samples.append(
                    Sample(
                        float(t), float(p), float(c), int(a), int(m), float(v), int(u)
                    )
                )
        except (ValueError, OSError) as exc:
            self.failure = exc

    def __enter__(self):
        self.thread.start()
        try:
            deadline = time.monotonic() + 5
            while (
                not self.samples
                and self.failure is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            require(self.samples, "No GPU telemetry samples received")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type, exc, tb):
        self.child.stdin.close()
        self.thread.join(timeout=3)
        require(not self.thread.is_alive(), "GPU telemetry did not stop")
        self.child.stdout.close()
        require(self.child.wait(timeout=3) == 0, "polling failed")
        if self.failure is not None and exc is None:
            raise RuntimeError("Live telemetry failed") from self.failure

    def through(self, end):
        deadline = time.monotonic() + 3
        while (
            self.samples[-1].t < end
            and self.failure is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        require(self.samples[-1].t >= end, "End of generation is missing telemetry")


def energy(samples, start, end, tokens, source):
    require(tokens > 0 and end > start and len(samples) >= 2, "Empty generation window")
    require(
        samples[0].t <= start and samples[-1].t >= end, "Unbracketed generation window"
    )
    used = [sample for sample in samples if start <= sample.t <= end]
    timestamps = [sample.t for sample in used]
    require(
        len(timestamps) > 1 and timestamps[-1] > timestamps[0],
        "Insufficient telemetry samples",
    )
    measured = (len(used) - 1) / (timestamps[-1] - timestamps[0])
    energy_j = 0.0
    for left, right in pairwise(samples):
        begin, finish = max(left.t, start), min(right.t, end)
        if begin >= finish:
            continue
        slope = (right.power - left.power) / (right.t - left.t)
        mean_w = left.power + slope * ((begin + finish) / 2 - left.t)
        energy_j += mean_w * (finish - begin)
    require(math.isfinite(energy_j) and energy_j > 0, "Invalid integrated GPU energy")
    active = unknown = 0
    for sample in used:
        active |= sample.active
        unknown |= sample.active & ~sample.supported
    require(
        measured >= MIN_HZ and unknown == 0,
        f"Telemetry gate failed: {measured:.2f} Hz, mask {unknown}",
    )
    max_gap = max(b.t - a.t for a, b in pairwise(samples) if a.t < end and b.t > start)
    require(
        max_gap <= 0.2,
        "Telemetry has an in-window sampling gap above 200 ms",
    )
    return {
        "source": source,
        "energy_power_status": ENERGY_STATUS,
        "disclaimer": DISCLAIMER,
        "target_hz": TARGET_HZ,
        "measured_hz": measured,
        "sample_count": len(used),
        "max_sample_gap_s": max_gap,
        "nvml_avg_power_w": energy_j / (end - start),
        "energy_j_per_tok": energy_j / tokens,
        "energy_tok_per_j": tokens / energy_j,
        "energy_wh_run": energy_j / 3600,
        "gpu_temp_c": max(s.temp for s in used),
        "throttle_mask": active,
        "unknown_bits": unknown,
        "window": "timed interval",
    }


if __name__ == "__main__":
    poll_board(sys.argv[1])
