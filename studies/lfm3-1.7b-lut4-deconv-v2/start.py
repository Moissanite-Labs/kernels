"""Validate frozen inputs and regenerate calibration teacher states."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from safetensors.torch import save_file
from common import (
    BASE,
    HERE,
    RES,
    TMP,
    calibration,
    controls,
    fingerprint,
    install,
    path,
    read,
    run,
    slots,
    store,
    student,
    teacher,
    val,
    check,
)
from preflight import SOURCE, REVISION, sha


def start():
    for line in (RES / "registration.sha256").read_text().splitlines():
        digest, name = line.split()
        fingerprint(HERE / name, digest)
    pins = read(HERE / "pins.json")
    fingerprint(BASE, pins["base"])
    for name, k in controls.items():
        fingerprint(path(name), pins["controls"][k])
    for k, digest in pins["source"].items():
        fingerprint(SOURCE / k, digest)
    check(SOURCE.name == REVISION, "revision")
    _, ids = calibration()
    t = teacher().cuda()
    h = t.model(ids, use_cache=False).last_hidden_state
    hidden = TMP / "cal_hidden.safetensors"
    save_file({"hidden": h.cpu()}, str(hidden))
    fingerprint(hidden, pins["hidden"])
    del t
    torch.cuda.empty_cache()
    m = student()
    if os.environ.get("M2_REFERENCE"):
        import shutil

        source = Path(os.environ["M2_REFERENCE"])
        fingerprint(source, pins["M2"])
        shutil.copyfile(source, path("M2"))
    else:
        from sequential import jacobi

        install(m, slots("S1"))
        store("M2", jacobi(teacher(), m, ids))
    fingerprint(path("M2"), pins["M2"])
    scores = {}
    for arm in ("A", "S1", "v1", "M2"):
        install(m, slots(arm))
        scores[arm] = val(m, ids, h, 48)
    print(scores)
    return dict(hyper=scores, pins=pins, hidden_sha256=sha(hidden), revision=REVISION)


if __name__ == "__main__":
    run("start", start)
