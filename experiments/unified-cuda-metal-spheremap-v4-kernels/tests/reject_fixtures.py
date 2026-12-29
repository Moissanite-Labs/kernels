"""Exercise shape and range checks on private CPU fixtures before dispatch."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "metal"))
from bench_mlx import check


def reject(root, name, change):
    path = root / name
    original = path.read_bytes()
    try:
        path.write_bytes(change(original))
        try:
            check(root)
        except ValueError:
            return
        raise RuntimeError(f"accepted corrupt {name}")
    finally:
        path.write_bytes(original)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    check(directory)
    for filename in ("lut3/route", "w803/raw", "w804/raw", "lut4/meta",
                     "attn/clock", "attn/params"):
        reject(directory, filename, lambda x: b"\xff"*4 + x[4:])
    reject(directory, "lut3/raw", lambda x: x[:-1])
    check(directory)
    print("corrupt_peer_inputs_rejected=7")
