import ctypes as ct
import math
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

from lut4 import check as require

DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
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


class NvmlMemory(ct.Structure):
    _fields_ = [(field, ct.c_ulonglong) for field in ("total", "free", "used")]


class Nvml:
    """Read NVML directly through the NVIDIA driver, with no Python package dependency."""

    def __init__(self, gpu):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.call(self.lib.nvmlInit_v2)
        try:
            self.handle = ct.c_void_p()
            self.call(
                self.lib.nvmlDeviceGetHandleByUUID,
                ct.c_char_p(gpu.encode()),
                ct.byref(self.handle),
            )
            self.active = self.symbol(
                "nvmlDeviceGetCurrentClocksEventReasons",
                "nvmlDeviceGetCurrentClocksThrottleReasons",
            )
            supported = self.symbol(
                "nvmlDeviceGetSupportedClocksEventReasons",
                "nvmlDeviceGetSupportedClocksThrottleReasons",
            )
            self.mask = ct.c_ulonglong()
            self.call(supported, self.handle, ct.byref(self.mask))
        except BaseException:
            self.close()
            raise

    def symbol(self, preferred, legacy):
        return getattr(self.lib, preferred, None) or getattr(self.lib, legacy)

    @staticmethod
    def call(function, *args):
        status = function(*args)
        if status:
            raise RuntimeError(f"{function.__name__} returned NVML status {status}")

    def read(self):
        mw, temp, mask, memory = (
            ct.c_uint(),
            ct.c_uint(),
            ct.c_ulonglong(),
            NvmlMemory(),
        )
        ts = time.monotonic()
        self.call(self.lib.nvmlDeviceGetPowerUsage, self.handle, ct.byref(mw))
        self.call(
            self.lib.nvmlDeviceGetTemperature, self.handle, ct.c_uint(0), ct.byref(temp)
        )
        self.call(self.active, self.handle, ct.byref(mask))
        self.call(self.lib.nvmlDeviceGetMemoryInfo, self.handle, ct.byref(memory))
        return Sample(
            ts,
            mw.value / 1000,
            temp.value,
            mask.value,
            self.mask.value,
            memory.used / 2**20,
        )

    def close(self):
        self.call(self.lib.nvmlShutdown)


class Sampler:
    def __init__(self, gpu):
        self.gpu = gpu
        self.stop = threading.Event()
        self.samples = []
        self.failure = None
        self.backend = Nvml(gpu)
        self.samples.append(self.backend.read())
        self.source = "NVML (direct)"
        self.thread = threading.Thread(target=self.collect, daemon=True)

    def collect(self):
        self.min_kib = 10**12
        tick = 0
        try:
            deadline = time.monotonic()
            while not self.stop.is_set():
                deadline += 1 / TARGET_HZ
                tick += 1
                if tick % 10 == 1:
                    kib = int(
                        Path("/proc/meminfo")
                        .read_text()
                        .split("MemAvailable:")[1]
                        .split()[0]
                    )
                    self.min_kib = min(self.min_kib, kib)
                    if kib < 8500 * 1024:
                        import _thread

                        _thread.interrupt_main()
                        raise MemoryError("Host memory guard")
                self.samples.append(self.backend.read())
                self.stop.wait(max(0, deadline - time.monotonic()))
        except Exception as exc:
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
        self.stop.set()
        self.thread.join(timeout=3)
        require(not self.thread.is_alive(), "GPU telemetry did not stop")
        if self.backend is not None:
            self.backend.close()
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
    for left, right in zip(samples, samples[1:]):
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
    max_gap = max(b - a for a, b in zip(timestamps, timestamps[1:]))
    require(max_gap <= 0.2, "Telemetry has an in-window sampling gap above 200 ms")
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
        "window": "128 cached greedy steps after prefill and warmup",
    }
