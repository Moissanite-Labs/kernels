"""Exercise every scaled mixer branch in the interpreter and with the SM86 backend."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import triton
from triton.runtime.driver import driver
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from spec45 import WIDTHS, CONTEXT, STEPS, require
import mixers45 as mix


def compile_one(fn, meta, sig):
    attrs = {(i,): [['tt.divisibility', 16]] for i, name in enumerate(fn.arg_names)
             if name not in meta and name != 'N'}
    src = ASTSource(fn, signature={k:'constexpr' if k in meta else sig[k] for k in fn.arg_names},
                    constexprs=meta, attrs=attrs)
    binary = triton.compile(src, target=GPUTarget('cuda', 86, 32),
                            options=dict(num_warps=1, enable_fp_fusion=False))
    require(binary.module is None and binary.asm['cubin'] and 'sm_86' in binary.asm['ptx'],
            'bad cross-compile')
    ptxas = Path(triton.__file__).parent / 'backends/nvidia/bin/ptxas'
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'mix.ptx'
        path.write_text(binary.asm['ptx'])
        log = subprocess.check_output([ptxas, '-arch=sm_86', '-v', '--fmad=false', path,
                                       '-o', os.devnull], stderr=subprocess.STDOUT, text=True)
    require('0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' in log, log)
    regs = int(re.search(r'Used (\d+) registers', log).group(1))
    require(regs < 128 and binary.metadata.shared <= 49152, 'resource usage')
    return dict(regs=regs, shared_bytes=binary.metadata.shared, spill_bytes=0)


def offline():
    data = {}
    with patch.object(driver, '_active', object()):
        for d in WIDTHS:
            for step in (True, False):
                data[f'observer_{d}_step{int(step)}'] = compile_one(
                    mix._observer, dict(H=d//4, STEP=step),
                    {n:'i32' if n == 'N' else '*fp32' for n in mix._observer.arg_names})
            for l in CONTEXT:
                data[f'rope_{d}_{l}'] = compile_one(
                    mix._rope_append, dict(D=d, CAP=l+STEPS),
                    {n:'*fp32' if n == 'Angles' else '*fp16' for n in mix._rope_append.arg_names})
    return data


def interpret():
    gen = torch.Generator().manual_seed(4587)
    errors = {}
    for d in WIDTHS:
        x = torch.randn(6, 15*d//4, generator=gen)
        x[0, :4] = 0.
        state = mix.zeros(d, 'cpu')
        out, s = mix.advance(x[:-1], state)
        last, e = mix.advance(x[-1:], s)
        ref, target = mix.reference(x, state, True)
        high = max(float((a-b).abs().max()) for a, b in zip((torch.cat((out, last)), *e),
                                                             (ref, *target), strict=True))
        require(high < 1e-4, f'observer error {high}')
        errors[str(d)] = high
        for l in CONTEXT:
            table = mix.angles(l+STEPS, 'cpu')
            kv = torch.zeros(2, d//64, l+STEPS, 64, dtype=torch.float16)
            x = torch.randn(1, 3*d, generator=gen).half()
            y = mix.append(x, table, kv, l)
            q, k, v = x.reshape(3, -1, 1, 64)
            require(torch.equal(y, mix.rotate(q, table[l])) and
                    torch.equal(kv[0, :, l:l+1], mix.rotate(k, table[l])) and
                    torch.equal(kv[1, :, l:l+1], v) and
                    not kv[:, :, :l].count_nonzero() and not kv[:, :, l+1:].count_nonzero(),
                    'rotary append error')
    return dict(observer_max_abs=errors, rope_exact=12)


if __name__ == '__main__':
    torch.set_num_threads(1)
    mode = os.getenv('TRITON_INTERPRET') == '1'
    require(sys.argv[1:] == ([] if mode else ['--offline-sm86']), 'mode')
    args = interpret() if mode else offline()
    require(not torch.cuda.is_initialized(), 'CUDA initialized')
    print(json.dumps(dict(result='PASS', checks=args, cuda_initialized=False), sort_keys=True, indent=2))
