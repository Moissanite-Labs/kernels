"""Lower the original FIFO orders to unrolled warp programs before timing."""
import csv
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SUITE = ROOT.parent / 'dial_compiler_suite'
sys.path.insert(0, str(SUITE))
import copy_engine_calibrator as kit
import dial_compiler as dial
from suite_common import need

SHARDS = 16
HEADER = 'id,arm,n,b,order,param,read_bytes,sink_bytes,kernel,prewaits,program,waits'

def cases():
    ps = kit.probes()
    with (SUITE/'copy_engine_probes.csv').open(newline='') as f:
        need(list(csv.DictReader(f)) == [{k:str(v) for k,v in p.items()} for p in ps], 'probe drift')
    need(len(ps)==222 and sum(p['split']=='fit' for p in ps)==36, 'split')
    for p in ps:
        for arm in ('static','fence'):
            yield (p['id'],arm,p['tiles'],p['buffers'],p['order'],p['param'],4,4,
                   kit.probe_order(p),arm=='fence')
    # Match Step 0's design point. No fitted parameter feeds these controls.
    for n in range(16,65):
        for b in range(2,8):
            m = dial.Machine(n,b,4,1,1,1)
            _,r,w = dial.run_split_queues(m)
            need(not dial.violations(m,r,w), 'split-queue plan')
            for label,order in [('naive',dial.grouped_order(n,1)),
                                ('batched',dial.grouped_order(n,b)),
                                ('linear',dial.linearize(r,w))]:
                yield -1,'sweep',n,b,label,0,4,4,order,label!='linear'
    # Contrast read width and sink width separately, holding order and waits fixed.
    for b in range(1,17):
        for shape,order in [('lag',kit.lag_order(64,b)),('batch',dial.grouped_order(64,b))]:
            for fence in (False,True):
                for read,sink in ((4,4),(4,1),(1,1)):
                    yield -1,'depth',64,b,shape,int(fence),read,sink,order,fence

def lower(n,b,order,fence):
    r = w = done = pre = 0
    ops = []
    for i,d in order:
        if d == dial.READ:
            need(i==r and r-w<b, 'read order or early reuse')
            if r-done==8:
                ops.append(('wait',0 if fence else 7))
                done = r if fence else done+1
                pre += 1
            ops.append(('read',i,i%b))
            r += 1
        else:
            need(d==dial.WRITE and i==w and w<r, 'write before read')
            if done<=w:
                k = 0 if fence else r-w-1
                need(0<=k<=7, 'immediate')
                ops.append(('wait',k))
                done = r-k
            ops.append(('sink',i%b))
            w += 1
        need(0<=r-done<=8 and w<=done<=r, 'credit violation')
    need(w==r==done==n,'incomplete')
    return tuple(ops),pre

def design():
    rows = [HEADER]
    keys = {}
    for idx,arm,n,b,label,param,read,sink,order,fence in cases():
        ops,pre = lower(n,b,order,fence)
        key = (b,read,sink,ops)
        uid = keys.setdefault(key,len(keys))
        code = ''.join('RW'[d] for i,d in order)
        waits = ''.join(str(x[1]) for x in ops if x[0]=='wait')
        rows.append(f'{idx},{arm},{n},{b},{label},{param},{read*512},{sink*512},{uid},{pre},{code},{waits}')
    return '\n'.join(rows)+'\n',list(keys)

def shard(keys,j):
    lines = ['#include "warp.cuh"']
    registry = []
    for uid in range(j,len(keys),SHARDS):
        b,read,sink,ops = keys[uid]
        n = sum(x[0]=='read' for x in ops)
        lines.extend([f'extern "C" __global__ void probe_{uid}(const uint4* src, Result* out) {{',
                      f'  __shared__ uint4 ring[{32*b*read}];',
                      f'  Warp<{read},{sink}> tile(src, ring);',
                      '  Tick t = tile.start();'])
        for op,*args in ops:
            lines.append(f'  tile.{op}<{",".join(map(str,args))}>();')
        lines.extend(['  tile.finish(out,t);','}'])
        registry.append(f'  table[{uid}] = {{(const void*)probe_{uid},{n},{read},{sink}}};')
    return '\n'.join(lines+[f'void register_{j}(Entry* table) {{']+registry+['}',''])

def registry(keys):
    return (f'constexpr int Count={len(keys)};\n'+
            ''.join(f'void register_{j}(Entry*);\n' for j in range(SHARDS))+
            'void register_all(Entry* table) {\n'+
            ''.join(f'  register_{j}(table);\n' for j in range(SHARDS))+'}\n')

def emit(output, keys, padded=False):
    output.mkdir(parents=True, exist_ok=True)
    (output / "registry.inc").write_text(registry(keys), encoding="utf-8")
    for j in range(SHARDS):
        source = shard(keys, j)
        if padded:
            source = source.replace("__shared__ uint4 ring[", "__shared__ uint4 ring[768+0*")
        (output / f"k{j}.cu").write_text(source, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    programs, keys = design()
    need(programs == (ROOT / "programs.csv").read_text(encoding="utf-8"), "program drift")
    emit(args.output, keys)
    print(len(keys), "distinct kernels", len(programs.splitlines()) - 1, "cases")
