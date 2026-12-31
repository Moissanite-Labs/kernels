"""Execute literal kernels on CPU, or cross-compile unloaded SM_86 binaries."""
import json
import os
import sys
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from data import require
import scan_checks as scan
import verify_projections as projection

@torch.no_grad()
def integrated():
    from unittest.mock import patch
    import scan as s
    from braid import ADJ, FULL, RANKQ, fresh, convert, structured, relative
    from projections import PackedLinear
    ids = torch.randint(256,(1,130),generator=torch.Generator().manual_seed(4017))
    errors = {}
    for mode, source in ((FULL,fresh(ADJ,2303)), (RANKQ,structured(2303,'cpu'))):
        m, _ = convert(source,mode)
        _, state, _ = s.prefill(m,ids[:,:129])
        expected = s.step(m,ids[:,129:],state)
        with patch.object(PackedLinear,'forward',PackedLinear.fused), patch.object(s,'_one_ref',s._one_fused):
            actual = s.step(m,ids[:,129:],state)
        delta = relative(actual[0],expected[0])
        state_error = max((a-b).abs().max().item() for u,v in
                          zip(actual[1].layers, expected[1].layers,strict=True)
                          for a,b in zip(u,v,strict=True))
        require(delta < .01 and state_error < .01, 'integrated packed decode discrepancy')
        errors[mode] = dict(logit_rel=delta,state_max_abs=state_error)
    return errors



if __name__ == '__main__':
    torch.set_num_threads(1)
    interpreter = os.getenv('TRITON_INTERPRET') == '1'
    require(sys.argv[1:] in ([], ['--offline-sm86']) and
            (not interpreter or len(sys.argv) == 1), 'use interpreter or --offline-sm86 separately')
    if interpreter:
        row = dict(mode='interpreter', scan=scan.interpreter_checks(),
                   projection=projection.check_interpreter(), integrated=integrated())
    else:
        row = dict(mode='offline-sm86', scan=scan.offline_checks(),
                   projection=projection.check_offline())
    require(not torch.cuda.is_initialized(), 'CUDA initialized')
    print(json.dumps(dict(**row, result='PASS', cuda_initialized=False),
                     indent=2, sort_keys=True, allow_nan=False))
