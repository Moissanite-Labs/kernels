"""Optional reconstruction of the read-only controls from the pinned teacher."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safetensors.torch import save_file
from common import BASE, HERE, OLD, calibration, check, fingerprint, read, run, teacher
from factorial import calibrate
from lut4 import replace, serialize


def make():
    pins = read(HERE / "pins.json")
    labels, _ = calibration()
    check(
        not OLD.resolve().is_relative_to(HERE) and not BASE.exists(),
        "new external cache required",
    )
    m = replace(teacher().cuda(), True)
    serialize(m, BASE)
    fingerprint(BASE, pins["base"])
    arms, _ = calibrate(teacher(), m, labels)
    for name, values in arms.items():
        out = OLD / (name + ".slots.safetensors")
        check(not out.exists(), "existing control")
        save_file({k: v.contiguous() for k, v in values.items()}, str(out))
        fingerprint(out, pins["controls"][name])
    return pins["controls"]


if __name__ == "__main__":
    run("controls", make)
