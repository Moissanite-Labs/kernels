"""Additional intermediate batch timings to resolve the first FP16 win."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fast


def run(meter,lib):
    return fast.run(meter,lib,intermediate=True)
