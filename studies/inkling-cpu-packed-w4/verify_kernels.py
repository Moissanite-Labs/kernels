# SPDX-License-Identifier: Apache-2.0
"""Build and verify the CPU kernels. Timings are opt-in."""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

# Set before NumPy loads BLAS. The C slice requests its own OpenMP team.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

CPU = Path(__file__).resolve().parent / "cpu"
HIDDEN, INNER = 2304, 1152
MODEL_DIR = "models--thinkingmachines--Inkling-2-Mini"
REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
CAPS = (4.0, 25.0)
LAYERS = {4: 0, 8: 20}
# Two fixed groups of eight resident experts per layer, replayed in alternation.
EXPERT_IDS = {
    4: (125, 99, 97, 29, 116, 118, 18, 86, 88, 81, 103, 85, 120, 71, 54, 26),
    8: (23, 127, 0, 54, 93, 80, 46, 3, 7, 70, 81, 71, 74, 92, 18, 63),
}
P, I, N, F = ct.c_void_p, ct.c_int, ct.c_size_t, ct.c_float
O5_METHODS = ("wy", "sequential", "dense", "givens")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def ptr(array):
    return None if array is None else array.ctypes.data


class Projection(ct.Structure):
    _fields_ = [("weight", P), ("scale", P), ("outer", F)]


class Expert(ct.Structure):
    _fields_ = [("gate_up", Projection), ("down", Projection)]


def build(directory, source, name, flags, signatures):
    target = directory / (name + ".so")
    subprocess.run(
        ["gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
         "-shared", "-fPIC", *flags, str(CPU / source), "-o", str(target), "-lm"],
        check=True,
    )
    lib = ct.CDLL(str(target))
    for symbol, (result, arguments) in signatures.items():
        function = getattr(lib, symbol)
        function.restype = result
        function.argtypes = arguments
    return lib


def build_ink(directory, name, *flags):
    return build(directory, "inkling_w4_kernel.c", "ink_" + name, flags, {
        "ink_backend": (ct.c_char_p, []),
        "ink_bind_expert": (I, [I, P, N, ct.POINTER(Expert)]),
        "ink_unpack_codes": (None, [I, P, N, P]),
        "ink_decode_row": (I, [I, P, P, F, N, P]),
        "ink_matvec": (I, [I, P, P, F, N, N, P, P]),
        "ink_slice": (I, [ct.POINTER(Expert), I, P, P, I, P, I, I, F, F, I, P]),
    })


def build_o5(directory, dtype, scalar):
    flags = ["-DO5_SCALAR", "-fno-tree-vectorize"] if scalar else ["-march=native"]
    if dtype == np.float32:
        flags.append("-DO5_FP32")
    name = f"o5_{np.dtype(dtype).itemsize}_{'scalar' if scalar else 'native'}"
    return build(directory, "o5_wy_crossover.c", name, flags, {
        "o5_lanes": (I, []),
        "o5_prepare": (I, [I, N, P, P, P]),
        "o5_repeat": (None, [I, N, I, N, P, P, P, P]),
        **{"o5_" + method: (None, [I, N, P, P, P, P]) for method in O5_METHODS},
    })


def e4m3_reference(code):
    fraction = code & 7
    exponent = (code >> 3) & 15
    if exponent == 15 and fraction == 7:
        return math.nan
    magnitude = math.ldexp(8 + fraction, exponent - 10) if exponent else fraction / 512
    return math.copysign(magnitude, -1 if code >= 128 else 1)


E4M3 = np.array([e4m3_reference(i) for i in range(256)], dtype=np.float32)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                dtype=np.float32)
E8M0 = np.array([math.ldexp(1, i - 127) for i in range(255)] + [math.nan], dtype=np.float32)


def bf16(values):
    # Round ties to even using the low 16 bits of each FP32 value.
    words = values.view(np.uint32)
    upper = words >> 16
    lower = words & 0xffff
    increment = (lower > 0x8000) | ((lower == 0x8000) & ((upper & 1) != 0))
    return ((upper + increment) << 16).view(np.float32)


def pack(codes, bits):
    if bits == 8:
        return codes
    return codes[..., ::2] | (codes[..., 1::2] << 4)


def unpack(packed, bits):
    if bits == 8:
        return packed
    out = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    out[..., ::2] = packed % 16
    out[..., 1::2] = packed // 16
    return out


def decode(packed, scales, outer, bits):
    codes = unpack(packed, bits)
    if bits == 4:
        decoded = E2M1[codes] * np.repeat(E4M3[scales], 16, axis=-1) * np.float32(outer)
    else:
        decoded = E4M3[codes] * np.repeat(E8M0[scales], 32, axis=-1)
    return bf16(decoded)


def check_codes(lib, bits, packed, count):
    expected = unpack(packed, bits).reshape(-1)[:count]
    actual = np.empty(count, dtype=np.uint8)
    lib.ink_unpack_codes(bits, ptr(packed), count, ptr(actual))
    require(np.array_equal(actual, expected), f"{bits}-bit integer unpack mismatch")


def check_packed_rows(lib, bits):
    block = 16 if bits == 4 else 32
    # Use each finite E4M3FN scale with every E2M1 code, and each finite
    # E4M3FN weight with E8M0 scales in the subnormal and normal ranges.
    finite = np.array([i for i in range(256) if i % 128 != 127], dtype=np.uint8)
    if bits == 4:
        codes = np.tile(np.arange(16, dtype=np.uint8), finite.size)
        scales, outer = finite, np.float32(0.79137)
    else:
        codes = np.tile(np.resize(finite, 256), 5)
        scales = np.repeat(np.array([0, 1, 9, 10, 127], dtype=np.uint8), 8)
        outer = np.float32(1)
    packed = pack(codes, bits)
    check_codes(lib, bits, packed, codes.size - 1)
    decoded = np.empty(codes.size, dtype=np.float32)
    require(lib.ink_decode_row(bits, ptr(packed), ptr(scales), outer, codes.size, ptr(decoded)) == 0,
            f"{bits}-bit decode rejected a complete row")
    expected = decode(packed, scales, outer, bits)
    require(decoded.tobytes() == expected.tobytes(), f"{bits}-bit BF16 decode mismatch")

    # Powers-of-two inputs and small codes make all products and partial sums
    # exactly representable in FP32. Reduction order can vary with SIMD width.
    rows, cols = 13, 5 * block
    grid = np.arange(rows * cols).reshape(rows, cols)
    if bits == 4:
        codes = grid * 13 % 16
    else:
        codes = (32 + grid * 13 % 48) | ((grid % 3 == 1) << 7)
    weights = pack(codes.astype(np.uint8), bits)
    scale_grid = np.arange(rows * cols // block).reshape(rows, -1)
    scales = (scale_grid % 8 + (32 if bits == 4 else 120)).astype(np.uint8)
    x = ((np.arange(cols) % 11 - 5) * .25).astype(np.float32)
    actual = np.empty(rows, dtype=np.float32)
    weights_ref = decode(weights, scales, outer, bits)
    expected = (weights_ref.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
    require(lib.ink_matvec(bits, ptr(weights), ptr(scales), outer, rows, cols, ptr(x), ptr(actual)) == 0,
            f"{bits}-bit matvec rejected a complete matrix")
    require(actual.tobytes() == expected.tobytes(), f"{bits}-bit matvec mismatch")
    require(lib.ink_matvec(bits, ptr(weights), ptr(scales), outer, rows, cols - 1,
                          ptr(x), ptr(actual)) == -1, f"{bits}-bit matvec accepted a partial block")

    # One-hot inputs also check the SIMD decode inside matvec, including the
    # MXFP8 subnormal-scale branch. A dot product loses the sign of a zero.
    if bits == 8:
        scales[:, 0] = np.resize(np.array([0, 1, 9, 10, 246, 247], dtype=np.uint8), rows)
        weights_ref = decode(weights[:, :block], scales[:, :1], outer, bits)
    for i in range(block):
        x.fill(0)
        x[i] = 1
        require(lib.ink_matvec(bits, ptr(weights), ptr(scales), outer, rows, cols,
                              ptr(x), ptr(actual)) == 0, "one-hot matvec failed")
        require(np.array_equal(actual, weights_ref[:, i]), f"{bits}-bit one-hot decode mismatch")
    return {"bf16_values_bit_exact": int(decoded.size), "matvec_rows_bit_exact": rows}


def projection_fields(bits, cols):
    fields = [("", "U8" if bits == 4 else "F8_E4M3", (HIDDEN, cols * bits // 8)),
              ("_scale", "F8_E4M3" if bits == 4 else "U8", (HIDDEN, cols // (16 if bits == 4 else 32)))]
    if bits == 4:
        fields.extend([("_amax", "F32", ()), ("_outer_scale_denominator", "F32", ())])
    return fields


def expert_parts(blob, bits):
    offset = 0
    for cols in (HIDDEN, INNER):
        fields = []
        for _, dtype, shape in projection_fields(bits, cols):
            field = np.frombuffer(blob, dtype="<f4" if dtype == "F32" else np.uint8,
                                  count=math.prod(shape), offset=offset).reshape(shape)
            offset += field.nbytes
            fields.append(field)
        outer = fields[2] / fields[3] if bits == 4 else np.float32(1)
        yield *fields[:2], outer
    require(offset == len(blob), "incorrect expert length")


def synthetic_blob(bits):
    rng = np.random.default_rng(713 + bits)
    chunks = []
    for cols in (HIDDEN, INNER):
        weight = rng.integers(0, 256, size=(HIDDEN, cols * bits // 8), dtype=np.uint8)
        if bits == 8:
            weight[(weight & 127) == 127] -= 1
        scales = rng.integers(8 if bits == 4 else 111, 28 if bits == 4 else 115,
                              size=(HIDDEN, cols // (16 if bits == 4 else 32)), dtype=np.uint8)
        chunks.extend((weight.tobytes(), scales.tobytes()))
        if bits == 4:
            chunks.append(np.array([0.875, 1], dtype="<f4").tobytes())
    return b"".join(chunks)


def bind(lib, slots, eid, blob, bits):
    raw = np.frombuffer(blob, dtype=np.uint8)
    require(lib.ink_bind_expert(bits, ptr(raw), raw.size, ct.byref(slots[eid])) == 0,
            "packed expert was rejected")


def slice_output(lib, slots, ids, gains, x, bits, bf16_mode, threads, caps):
    out = np.empty_like(x)
    status = lib.ink_slice(slots, len(slots), ptr(ids), ptr(gains), ids.size, ptr(x),
                           bits, bf16_mode, *caps, threads, ptr(out))
    require(status == 0, "expert slice was rejected")
    return out


def expert_reference(blob, x, bits, bf16_mode, caps):
    gate_up, down = (decode(*parts, bits) for parts in expert_parts(blob, bits))
    pair = gate_up @ x
    if bf16_mode:
        pair = bf16(pair)
    gate, up = pair[::2], pair[1::2]
    activation = (np.tanh(gate / caps[0]) * caps[0]) / (1 + np.exp(-gate))
    activation *= np.tanh(up / caps[1]) * caps[1]
    result = down @ (bf16(activation) if bf16_mode else activation)
    return bf16(result) if bf16_mode else result


def check_slice(libraries, bits):
    blob = synthetic_blob(bits)
    slots = (Expert * 4)()
    ref_lib = next(iter(libraries.values()))
    for eid in (0, 2):
        bind(ref_lib, slots, eid, blob, bits)
    raw = np.frombuffer(blob, dtype=np.uint8)
    for length in (raw.size - 1, raw.size + 1):
        require(ref_lib.ink_bind_expert(bits, ptr(raw), length, ct.byref(Expert())) == -1,
                "incorrect expert length was accepted")
    codes = 0
    for weights, scales, _ in expert_parts(blob, bits):
        count = weights.size * (8 // bits)
        for lib in libraries.values():
            check_codes(lib, bits, weights, count)
        codes += count
    x = bf16(np.random.default_rng(730).normal(0, .015, HIDDEN).astype(np.float32))
    ids = np.array([2, 3, 0, -1], dtype=np.int32)
    gains = np.array([.25, 1, .5, 1], dtype=np.float32)
    for bf16_mode in (0, 1):
        ref = expert_reference(blob, x, bits, bf16_mode, CAPS)
        expected = .5 * ref + .25 * ref
        if bf16_mode:
            expected = bf16(expected)
        for name, lib in libraries.items():
            actual = slice_output(lib, slots, ids, gains, x, bits, bf16_mode, 1, CAPS)
            require(np.allclose(actual, expected, rtol=.01 if bf16_mode else 0, atol=2e-7),
                    f"{name} {bits}-bit expert output mismatch")
            threaded = slice_output(lib, slots, ids, gains, x, bits, bf16_mode, 8, CAPS)
            require(actual.tobytes() == threaded.tobytes(), "thread count changed the expert sum")
            dropped = slice_output(lib, slots, ids[[1, 3]], gains[:2], x, bits, bf16_mode, 8, CAPS)
            require(np.count_nonzero(dropped) == 0, "absent experts contributed to the sum")
    return codes


def prepare_o5(lib, normals):
    k, _, n = normals.shape
    vectors = np.empty_like(normals)
    triangular = np.empty((k * (k + 1) // 2, n), dtype=normals.dtype)
    require(lib.o5_prepare(k, n, ptr(normals), ptr(vectors), ptr(triangular)) == 0,
            "WY preparation failed")
    beta = np.ascontiguousarray(triangular[np.cumsum(np.arange(1, k + 1)) - 1])
    return vectors, triangular, beta


def dense_reference(normals):
    q = np.broadcast_to(np.eye(5), (normals.shape[-1], 5, 5)).copy()
    for step in normals:
        vectors = step.T.astype(np.float64)
        vectors /= np.max(np.abs(vectors), axis=1, keepdims=True)
        q -= (2 * vectors[:, :, None] * (vectors[:, None, :] @ q)
              / np.sum(vectors * vectors, axis=1)[:, None, None])
    return q


def o5_inputs(lib, normals, angles, x, parity, exact=False):
    k, _, n = normals.shape
    v, triangular, beta = prepare_o5(lib, normals)
    q = dense_reference(normals)
    dense = np.ascontiguousarray(q.transpose(1, 2, 0), dtype=x.dtype)
    cosines, sines = np.cos(angles), np.sin(angles)
    givens = np.array([cosines[0], sines[0], cosines[1], sines[1]], dtype=x.dtype)
    expected = (q @ x.T[..., None])[..., 0].T
    rotated = np.empty_like(x)
    rotated[0:4:2] = cosines * x[0:4:2] - sines * x[1:4:2]
    rotated[1:4:2] = sines * x[0:4:2] + cosines * x[1:4:2]
    rotated[4] = parity * x[4]
    tol = 8e-6 if x.dtype == np.float32 else 2e-14
    cases = ((k, v, triangular), (k, v, beta), (k, dense, None), (parity, givens, None))
    out = np.empty_like(x)
    for mode, (method, (order, a, b)) in enumerate(zip(O5_METHODS, cases)):
        getattr(lib, "o5_" + method)(order, n, ptr(a), ptr(b), ptr(x), ptr(out))
        target = rotated if method == "givens" else expected
        require(np.allclose(out, target, rtol=0, atol=tol), f"O(5) {method} output mismatch")
        if exact:
            require(out.tobytes() == target.astype(x.dtype).tobytes(),
                    f"O(5) {method} signed-axis matvec mismatch")
        state = x.copy()
        lib.o5_repeat(mode, 1, order, n, ptr(a), ptr(b), ptr(state), ptr(out))
        require(np.allclose(out, target, rtol=0, atol=tol), f"O(5) {method} repeat mismatch")
    return cases


def check_o5(lib, dtype):
    rng = np.random.default_rng(5)
    lanes = lib.o5_lanes()
    n = 2 * max(lanes, 4)
    signed_axes = np.broadcast_to(np.eye(5, dtype=dtype)[:, :, None], (5, 5, n)).copy()
    exact_x = np.arange(1, 5 * n + 1, dtype=dtype).reshape(5, n)
    for k in range(6):
        normals = rng.normal(size=(k, 5, n)).astype(dtype)
        normals[:, :, 0] = np.array([1., -1., 0., 0., 0.], dtype=dtype)[None, :]
        normals *= np.geomspace(2. ** -70, 2. ** 70, num=k).astype(dtype)[:, None, None]
        x = rng.normal(size=(5, n)).astype(dtype)
        angles = rng.uniform(-math.pi, math.pi, size=(2, n))
        o5_inputs(lib, normals, angles, x, (-1) ** k)
        o5_inputs(lib, signed_axes[:k], np.zeros((2, n)), exact_x, (-1) ** k, exact=True)
    bad = np.zeros((1, 5, lanes), dtype=dtype)
    v, t = np.empty_like(bad), np.empty(lanes, dtype=dtype)
    require(lib.o5_prepare(6, lanes, ptr(bad), ptr(v), ptr(t)) == -1, "invalid WY order accepted")
    for invalid in (0, math.nan, math.inf):
        bad[0, 0, -1] = invalid
        require(lib.o5_prepare(1, lanes, ptr(bad), ptr(v), ptr(t)) == -2,
                "invalid WY normal accepted")
    return {"lanes": lanes, "orders": list(range(6)), "methods": list(O5_METHODS),
            "bit_exact_signed_axis_matvecs": 6}


def benchmark_o5(lib, dtype):
    rng = np.random.default_rng(5)
    timings = {}
    for n in (64, 256, 1024):
        for k in (1, 3, 4, 5):
            normals = rng.normal(size=(k, 5, n)).astype(dtype)
            angles = rng.uniform(-math.pi, math.pi, size=(2, n))
            x = rng.normal(size=(5, n)).astype(dtype)
            cases = o5_inputs(lib, normals, angles, x, 1)
            rates = {}
            for mode, (order, a, b) in enumerate(cases):
                elapsed = []
                for _ in range(6):
                    state, work = x.copy(), np.empty_like(x)
                    start = time.perf_counter()
                    lib.o5_repeat(mode, 16000, order, n, ptr(a), ptr(b), ptr(state), ptr(work))
                    elapsed.append(time.perf_counter() - start)
                rates[O5_METHODS[mode]] = n * 16000 / statistics.median(elapsed[1:]) / 1e6
            timings[f"B{n}_k{k}"] = rates
    return timings


def snapshot_dir(cache):
    for candidate in (cache, cache / MODEL_DIR / "snapshots" / REVISION,
                      cache / "hub" / MODEL_DIR / "snapshots" / REVISION):
        if (candidate / "model.safetensors.index.json").is_file():
            return candidate
    raise RuntimeError("Inkling-2-Mini index missing. Pass the hub cache or a local snapshot.")


def read_experts(snapshot, index, bits, ids):
    layer = LAYERS[bits]
    prefix = f"model.llm.layers.{layer}.mlp.experts."
    chunks = {eid: [] for eid in ids}
    for projection, cols in (("w13", HIDDEN), ("w2", INNER)):
        for suffix, dtype, shape in projection_fields(bits, cols):
            key = prefix + projection + "_weight" + suffix
            shard = index.get(key)
            require(isinstance(shard, str) and Path(shard).name == shard and shard.endswith(".safetensors"),
                    f"missing or invalid shard entry for {key}")
            require((snapshot / shard).is_file(), f"checkpoint shard missing for {key}")
            with (snapshot / shard).open("rb") as stream:
                header_bytes = int.from_bytes(stream.read(8), "little")
                require(0 < header_bytes <= 100_000_000, "invalid safetensors header length")
                header = json.loads(stream.read(header_bytes))
                entry = header.get(key, {})
                shared = suffix == "_outer_scale_denominator"
                count = 1 if shared else 128
                length = math.prod(shape) * (4 if dtype == "F32" else 1)
                require(entry.get("shape") == [count, *shape] and entry.get("dtype") == dtype,
                        f"unexpected tensor layout for {key}")
                begin, end = entry["data_offsets"]
                require(begin >= 0 and end - begin == count * length
                        and 8 + header_bytes + end <= os.fstat(stream.fileno()).st_size,
                        f"invalid tensor extent for {key}")
                for eid in ids:
                    stream.seek(8 + header_bytes + begin + (0 if shared else eid * length))
                    payload = stream.read(length)
                    require(len(payload) == length, f"truncated tensor for {key}")
                    chunks[eid].append(payload)
    return {eid: b"".join(parts) for eid, parts in chunks.items()}


def latency_ms(function, calls):
    start = time.perf_counter()
    function()
    elapsed = time.perf_counter() - start
    repeats = max(1, min(4000, int(.025 / elapsed)))
    windows = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(repeats):
            function()
        windows.append((time.perf_counter() - start) / (calls * repeats))
    return 1000 * statistics.median(windows)


def benchmark_cached(lib, cache):
    snapshot = snapshot_dir(cache)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((snapshot / "config.json").read_text())["text_config"]
    caps = (config["mlp_gate_softcap"], config["mlp_up_softcap"])
    gains = np.array([.16, .12, .12, .15, .14, .11, .10, .10], dtype=np.float32)
    timings = {}
    for bits, selected in EXPERT_IDS.items():
        x = bf16(np.random.default_rng(730 + bits).normal(0, .28, HIDDEN).astype(np.float32))
        blobs = read_experts(snapshot, index, bits, selected)
        slots = (Expert * 128)()
        for eid, blob in blobs.items():
            bind(lib, slots, eid, blob, bits)
        routes = np.array(selected, dtype=np.int32).reshape(2, 8)[:, ::-1].copy()
        codes = 0
        for weights, _, _ in expert_parts(blobs[selected[0]], bits):
            count = weights.size * 8 // bits
            check_codes(lib, bits, weights, count)
            codes += count

        def apply(ids, mode, threads):
            return slice_output(lib, slots, ids, gains, x, bits, mode, threads, caps)

        errors = {}
        for mode in (0, 1):
            errors[mode] = 0
            for ids in routes:
                expected = np.zeros_like(x)
                for pos in np.argsort(ids):
                    expected += expert_reference(blobs[ids[pos]], x, bits, mode, caps) * gains[pos]
                if mode:
                    expected = bf16(expected)
                actual = apply(ids, mode, 8)
                require(np.isfinite(actual).all() and np.isfinite(expected).all(),
                        f"{bits}-bit cached expert output was nonfinite")
                # BF16 rounding inside the gate can affect small outputs after
                # cancellation. Bound the error against the whole output scale.
                error = float(np.max(np.abs(actual - expected)))
                tolerance = max(1e-6, 2. ** -7 * float(np.max(np.abs(expected)))) if mode else 1e-6
                require(error <= tolerance, f"{bits}-bit cached expert error {error} exceeds {tolerance}")
                require(actual.tobytes() == apply(ids, mode, 1).tobytes(),
                        "thread count changed the cached expert sum")
                errors[mode] = max(errors[mode], error)

        def apply_pair():
            for ids in routes:
                apply(ids, 1, 8)

        timings[bits] = {"layer": LAYERS[bits], "8_thread_ms": latency_ms(apply_pair, len(routes)),
                         "exact_unpacked_codes": codes, "fp32_max_abs_error": errors[0],
                         "bf16_max_abs_error": errors[1]}
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-cache", type=Path, help="benchmark experts from a local hub cache or snapshot")
    parser.add_argument("--o5-benchmark", action="store_true", help="time the FP32 and FP64 O(5) batch sweep")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="inkling-cpu-") as temp:
        directory = Path(temp)
        native = build_ink(directory, "native", "-march=native", "-fopenmp")
        scalar = build_ink(directory, "scalar", "-DINK_SCALAR", "-fno-tree-vectorize")
        require(scalar.ink_backend() == b"scalar", "scalar packed kernel did not build")
        libraries = {"native": native, "scalar": scalar}
        if native.ink_backend() == b"avx2+avx512f":
            avx2 = build_ink(directory, "avx2", "-march=native", "-mno-avx512f", "-fopenmp")
            require(avx2.ink_backend() == b"avx2", "AVX2-only packed kernel did not build")
            libraries["avx2"] = avx2
        checks = {name: {"backend": lib.ink_backend().decode(),
                         "rows": {bits: check_packed_rows(lib, bits) for bits in LAYERS}}
                  for name, lib in libraries.items()}
        result = {
            "packed": checks,
            "o5": {},
            "synthetic_exact_unpacked_codes_per_backend": sum(check_slice(libraries, bits) for bits in LAYERS),
        }
        for dtype in (np.float32, np.float64):
            label = np.dtype(dtype).name
            o5 = build_o5(directory, dtype, False)
            fallback = build_o5(directory, dtype, True)
            require(fallback.o5_lanes() == 1, "scalar O(5) kernel did not build")
            result["o5"][label] = {"native": check_o5(o5, dtype), "scalar": check_o5(fallback, dtype)}
            if args.o5_benchmark:
                result.setdefault("o5_million_head_ops_per_second", {})[label] = benchmark_o5(o5, dtype)
        if args.hf_cache is not None:
            result["cached_checkpoint"] = benchmark_cached(native, args.hf_cache)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
