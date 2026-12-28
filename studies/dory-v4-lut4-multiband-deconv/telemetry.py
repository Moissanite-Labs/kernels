def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


import hashlib
import os
import sys
import threading
import subprocess
import select
import time
from pathlib import Path
from typing import NamedTuple

DISCLAIMER = "Uncontrolled laptop GPU board-only telemetry (excluding CPU, RAM, and display); power and energy readings depend on thermal state, ambient temperature, fan curve, and dynamic power limits."
TARGET_HZ = 100


class Sample(NamedTuple):
    t: float
    power: float
    temp: float
    active: int
    supported: int
    memory_mib: float
    utilization: int


import base64
import importlib.util

try:
    import pynvml as nv
except ImportError:
    path = Path(os.environ["NVML_MODULE"])
    require(
        base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
        .decode()
        .rstrip("=")
        == "5a2y_Fdk2MC01iL_asICyGpFoUvkH8qpzkQvpi5OetY",
        "pynvml source",
    )
    spec = importlib.util.spec_from_file_location("pynvml", path)
    nv = importlib.util.module_from_spec(spec)
    sys.modules["pynvml"] = nv
    spec.loader.exec_module(nv)


class Nvml:
    def __init__(self, gpu):
        nv.nvmlInit()
        self.handle = nv.nvmlDeviceGetHandleByUUID(gpu)
        self.mask = nv.nvmlDeviceGetSupportedClocksEventReasons(self.handle)

    def read(self):
        h = self.handle
        return Sample(
            time.monotonic(),
            nv.nvmlDeviceGetPowerUsage(h) / 1000,
            nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
            nv.nvmlDeviceGetCurrentClocksEventReasons(h),
            self.mask,
            nv.nvmlDeviceGetMemoryInfo(h).used / 2**20,
            nv.nvmlDeviceGetUtilizationRates(h).gpu,
        )

    def close(self):
        nv.nvmlShutdown()


def poll_board(uuid):
    board = Nvml(uuid)
    try:
        deadline = time.monotonic()
        while True:
            print(*board.read(), flush=True)
            deadline += 1 / TARGET_HZ
            if select.select(
                [sys.stdin], [], [], max(0, deadline - time.monotonic() - 0.0006)
            )[0]:
                break
            while time.monotonic() < deadline:
                pass
    finally:
        board.close()


class Sampler:
    def __init__(self, gpu):
        self.samples = []
        self.failure = None
        self.source = "pynvml"
        # The polling process is a child of the same guarded stage. It can
        # sample while the model loader holds the interpreter lock.
        self.child = subprocess.Popen(
            [os.environ["PYTHON"], "-I", "-B", __file__, gpu],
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


if __name__ == "__main__":
    poll_board(sys.argv[1])
