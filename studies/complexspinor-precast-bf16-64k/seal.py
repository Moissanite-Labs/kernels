"""Seal the exact staged inventory after collecting the R4 receipts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_study import manifest

if __name__ == '__main__':
    Path('SHA256SUMS').write_bytes(manifest())
