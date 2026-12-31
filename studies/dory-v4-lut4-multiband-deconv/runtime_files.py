"""Only the prefill tile and two pinned digests may differ from the parent code."""

import hashlib
from data import check
from fingerprint import sha

LOADER = "dory_lut4_v4.py"
DECODER = "v4_turbo/decode.py"


def runtime_files(root, fingerprints, digest):
    def source(name):
        check(sha(root / name) == fingerprints["packed/" + name], "source " + name)
        return (root / name).read_bytes()

    old = b"8192 if self.data.dtype == torch.int8 else self.out_features"
    loader = source(LOADER)
    check(loader.count(old) == 1, "projection tiling")
    loader = loader.replace(old, b"8192")
    decoder = source(DECODER)
    for name, value in (
        (LOADER, hashlib.sha256(loader).hexdigest()),
        ("model.safetensors", digest),
    ):
        pin = fingerprints["packed/" + name].encode()
        check(decoder.count(pin) == 1, "pin " + name)
        decoder = decoder.replace(pin, value.encode())
    return {LOADER: loader, DECODER: decoder}
