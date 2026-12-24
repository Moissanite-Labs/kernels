"""Compile load controls for the untrained seed 42 network. No GPU needed."""
from collections import Counter
import json
from pathlib import Path
import re
import runpy
import subprocess
import tempfile


def measure(api, name, width):
    model = api["SpectralLOP3Net"](2352, width=width)
    index = {int(k): j for j, k in enumerate(model.used_input_features())}
    full = api["generate_sm86_foundry_cuda"](model, index)[0]
    symbol = "lop3_infer_cached_u8" if name == "dependent" else "lop3_infer_compact_u8"
    start = full.index('extern "C" __global__ void ' + symbol)
    end = full.index('extern "C" __global__ void', start + 1)
    kernel = full[start:end]
    if name in ("ldg", "ptx", "warp"):
        kernel = kernel.replace("const volatile", "const")
        load = r"load_nc(base + \1)" if name == "ptx" else r"__ldg(base + \1)"
        kernel = re.sub(r"base\[(\d+)\]", load, kernel)
        if name == "ptx":
            kernel = """
__device__ __forceinline__ uint32_t load_nc(const uint32_t* p) {
    uint32_t result;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(result) : "l"(p) : "memory");
    return result;
}
""" + kernel
        if name == "warp":
            kernel = kernel.replace('asm volatile("" ::: "memory");', '__syncwarp(__activemask());')
    with tempfile.TemporaryDirectory() as td:
        source = Path(td) / "control.cu"
        cubin = source.with_suffix(".cubin")
        source.write_text("#include <cuda_runtime.h>\n#include <stdint.h>\n" + kernel)
        log = subprocess.run([api["NVCC_BIN"], "-O3", "-arch=sm_86", "-std=c++17", "--cubin",
                              "-Xptxas=-v", str(source), "-o", str(cubin)],
                             check=True, text=True, capture_output=True).stderr
        sass = subprocess.check_output([api["CUOBJDUMP_BIN"], "--dump-sass", str(cubin)], text=True)
    return dict(mode=name, width=width, registers=int(re.search(r"Used (\d+) registers", log)[1]),
                spill_store_bytes=int(re.search(r"(\d+) bytes spill stores", log)[1]),
                spill_load_bytes=int(re.search(r"(\d+) bytes spill loads", log)[1]),
                opcodes=dict(Counter(re.findall(r"\b(?:LDG|STL|LDL|SHFL|WARPSYNC)[.\w]*", sass))))


if __name__ == "__main__":
    api = runpy.run_path(str(Path(__file__).with_name("benchmark.py")))
    rows = [measure(api, mode, 60) for mode in ("volatile", "ldg", "ptx", "warp", "dependent")]
    rows.append(measure(api, "ldg", 40))
    print(json.dumps(rows, sort_keys=True, indent=2))
