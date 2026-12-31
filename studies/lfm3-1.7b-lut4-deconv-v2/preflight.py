"""Input identities for an offline run."""

import os
import hashlib
from pathlib import Path

REVISION = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
SOURCE = Path(os.environ.get("LFM3_BASE_MODEL", "."))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
