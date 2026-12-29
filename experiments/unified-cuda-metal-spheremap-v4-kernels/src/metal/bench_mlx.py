"""Build the same ordered projection and attention functions via MLX."""
import argparse
import os
from pathlib import Path
from statistics import median
from struct import iter_unpack, unpack
from time import perf_counter_ns

NAMES = ("lut3", "lut4", "w803", "w804", "attn")
TYPES = {"params": "<u4", "meta": "<u2", "raw": "u1", "route": "<u4", "clock": "<u4"}
ENTRY = "// Native entry points."


def check(root):
    # Accept only the fixed shapes emitted by the private fixture builder.
    for name in NAMES:
        folder = root / name
        params = (folder / "params").read_bytes()
        if name == "attn":
            n, d = 96, 64
            if unpack("<4I", params) != (n, d, 64, 1):
                raise ValueError("invalid attention shape")
            sizes = dict(q=n*d*4, k=n*d*4, v=n*d*4, beta=d*2, omega=d*2,
                         clock=56*n, expected=n*d*4, label=4*n)
        else:
            rows, cols, batch, experts = 256, 768, 8, 3
            n = rows * cols * experts
            bits = int(name[-1])
            pairs = 6 - bits if name.startswith("w80") else 0
            if pairs:
                stride = 7 + 3*pairs
                length = (n // (2*pairs) * stride + 7) // 8
                sizes = dict(meta=2, raw=length, scalar=4, polar=640, signs=4)
            else:
                length = n * bits // 8
                sizes = dict(meta=n//32, raw=length, scalar=4 << bits,
                             polar=8 << (2*bits), signs=4*cols)
            sizes.update(x=4*batch*cols, route=4*batch, expected=4*batch*rows)
            if unpack("<8I", params)[:7] != (rows, cols, bits, pairs, experts, batch, length):
                raise ValueError("invalid projection shape")
            if max(unpack("<8I", (folder / "route").read_bytes())) >= experts:
                raise ValueError("invalid expert index")
        for key, expected in sizes.items():
            if (folder / key).stat().st_size != expected:
                raise ValueError(f"invalid byte count for {name}/{key}")
        if name == "attn":
            for row in iter_unpack("<14I", (folder / "clock").read_bytes()):
                if (not min(row) or max(row[-2:]) > 2 or
                        any(sum(row[i:i+3]) != 16384 for i in (0, 3, 6, 9))):
                    raise ValueError("invalid clock")
        elif name.startswith("lut"):
            for (word,) in iter_unpack("<H", (folder / "meta").read_bytes()):
                if ((word >> 9) & 31) == 31:
                    raise ValueError("invalid gain")
        elif name.startswith("w80"):
            raw = (folder / "raw").read_bytes()
            for bit in range(0, n // (2*pairs) * stride, stride):
                i = bit // 8
                cell = (int.from_bytes(raw[i:i+2], "little") >> (bit % 8)) & 127
                if cell >= 80:
                    raise ValueError("invalid folded centre")
    source = Path(__file__).with_name("sphere.metal").read_text()
    if source.count(ENTRY) != 1:
        raise ValueError("missing shared shader section")
    return source.split(ENTRY)[0]


def run(root, repeats, header):
    import mlx.core as mx
    import numpy as np

    mx.set_default_device(mx.gpu)
    print("mlx", mx.device_info())
    for name in NAMES:
        folder = root / name
        attention = name == "attn"
        names = (["params", "q", "k", "v", "beta", "omega", "clock"] if attention else
                 ["params", "meta", "raw", "scalar", "polar", "signs", "x", "route"])
        inputs = [mx.array(np.fromfile(folder / key, dtype=TYPES.get(key, "<f4"))) for key in names]
        mx.eval(*inputs)
        params = np.fromfile(folder / "params", dtype="<u4")
        reference = np.fromfile(folder / "expected", dtype="<f4")
        outputs = ["out", "labels"] if attention else ["out"]
        function = "sphere_attend" if attention else "sphere_project"
        # Keep the generated argument names separate from library identifiers.
        keys = ["arg_" + key for key in names]
        arguments = ", ".join(keys + outputs)
        body = f"""
            const uint idx = thread_position_in_grid.x;
            {function}({arguments}, idx / 32, ushort(idx % 32));
        """
        fn = mx.fast.metal_kernel(name=function + "_" + name, input_names=keys,
                                  output_names=outputs, source=body, header=header)
        for batch in ([1] if attention else [1, int(params[5])]):
            tasks = batch * int(params[0])
            count = tasks * int(params[1]) if attention else tasks
            shapes = [(count,), (tasks,)] if attention else [(count,)]
            types = [mx.float32, mx.uint32] if attention else [mx.float32]

            def call():
                result = fn(inputs=inputs, grid=(tasks*32, 1, 1), threadgroup=(32, 1, 1),
                            output_shapes=shapes, output_dtypes=types)
                mx.eval(*result)
                mx.synchronize()
                return result

            for _ in range(3):
                call()
            samples = []
            for _ in range(7):
                start = perf_counter_ns()
                for _ in range(repeats):
                    result = call()
                samples.append((perf_counter_ns() - start) / repeats / 1000)
            actual = np.asarray(result[0])
            if not np.isfinite(actual).all():
                raise ArithmeticError("nonfinite output")
            if attention:
                error = float(np.max(np.abs(actual-reference)))
                label = np.fromfile(folder / "label", dtype="<u4")
                if not error <= 2e-5 or not np.array_equal(np.asarray(result[1]), label):
                    raise ArithmeticError("attention or clock mismatch")
                stats = f"max_abs={error} labels_mismatched=0"
            else:
                mismatches = int(np.count_nonzero(actual.view("u4") != reference[:count].view("u4")))
                if mismatches:
                    raise ArithmeticError(f"{name} batch={batch} bit_mismatches={mismatches}")
                stats = "bit_mismatches=0"
            print(f"mlx {name} batch={batch} median_sync_us={median(samples):.3f} {stats}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("expected a positive repeat count")
    if not args.validate and os.environ.get("ALLOW_DEVICE") != "1":
        parser.error("device execution requires ALLOW_DEVICE=1")
    helper = check(args.root)
    if args.validate:
        print("peer fixture layouts=5 valid")
    else:
        run(args.root, args.repeats, helper)
