"""Offline invariants, including a fresh integration of the NVML samples."""
import ast
import csv
import json
import math
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
import fast
import parity
import boundary
import summarize
import fidelity
import triad
from runtime import Meter, check
from weights import sm


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def test_code():
    for f in ROOT.rglob('*.py'):
        check(not any(isinstance(n,ast.Assert) for n in ast.walk(ast.parse(f.read_text()))),f)
    w = np.random.default_rng(7).normal(size=(64,512))*.03
    for mode in range(3):
        codes,meta,ref,book = fast.packet(w,mode)
        check(codes.shape==(64,256) and meta.shape==(64,8),'packet bytes')
        gain = ((meta&16383)<<1).view('<f2').astype(float)
        check(np.array_equal(gain,sm.gain(meta&16383,9)),'scale bits')
        if mode==1:
            a = codes.reshape(-1,16)
            pos = np.arange(4)*2
            z = book[16:].reshape(-1,4)[a[:,:8]]+book[(a[:,8:,None]>>pos)&3]
            rebuilt = (z.reshape(-1,64)@sm.H)*np.tile(sm.signs(512),(64,1))
            rebuilt = (rebuilt*gain.reshape(-1,1)).reshape(ref.shape)
            check(np.allclose(rebuilt,ref,atol=1e-12),'W80 repack')
    check(len(list(fidelity.codecs(w[:2])))==6,'codec inventory')
    # Independent check of the forward logit bound on random contraction paths.
    rng = np.random.default_rng(55)
    s,target = rng.normal(size=(2,4096,32))
    book = rng.normal(size=(64,32))
    final = triad.ALPHA**triad.T
    oracle = ((final*s+(1-final)*target)@book.T).argmax(-1)
    for _ in range(triad.T):
        change = (1-triad.ALPHA)*(target-s)
        s += change
        z,delta = s@book.T,change@book.T
        winner = z.argmax(-1)
        top = np.partition(z,-2,axis=1)[:,-2:]
        bound = (delta.max(-1)-delta[np.arange(len(s)),winner])*triad.ALPHA/(1-triad.ALPHA)
        mask = top[:,1]-top[:,0]>bound+1e-9
        check(np.array_equal(winner[mask],oracle[mask]),'certificate')
    print('Codecs, gain plane, Python checks and stopping bound passed')


def test_claims(root, name, rows):
    """Validate the recorded accuracy claims, not just schema and row counts."""
    def total(rows, key):
        return sum(int(r[key]) for r in rows)
    if name == 'parity':
        check(all(int(r['mismatches']) == 0 and
                  all(float(r[k]) == 0 for k in
                      ('max_abs','relative_inf','max_pointwise','max_vector_l2'))
                  for r in rows), 'ordered CPU bit parity')
    if name == 'triad':
        for policy in ('clock','l2'):
            group = [r for r in rows if r['policy'] == policy]
            check(total(group,'queries') == 71680 and
                  all(int(r['flips']) == 0 for r in group), policy+' flips')
        check(all(0 <= int(r['joint']) <= int(r['answers']) <= int(r['queries'])
                  for r in rows), 'answer/joint counts')
        if root.resolve() == (ROOT/'results').resolve():
            expected = {'self':(10240,10240,5120),'raw':(192,0,0),
                        'fit8':(310,0,0),'fit16':(429,46,22),
                        'fit32':(10240,10240,5120),'shared':(10240,10240,5120),
                        'shuffle':(251,0,0)}
            for arm, counts in expected.items():
                q = [r for r in rows if r['arm']==arm and r['policy']=='full']
                cross = [r for r in q if r['composition']=='cross']
                check((total(q,'answers'),total(q,'joint'),total(cross,'joint'))==counts and
                      total(q,'queries')==10240 and total(cross,'queries')==5120,
                      arm+' recorded transfer')
            for policy, active in (('clock',1359183),('l2',2720205)):
                q = [r for r in rows if r['policy']==policy]
                check(total(q,'steps')==active and total(q,'budget')==3440640,
                      policy+' recorded step count')
    if name == 'fidelity':
        check(all(0 <= int(r[k]) <= int(r['tokens']) for r in rows
                  for k in ('channel_hits','logit_hits')), 'fidelity hit ranges')
        if root.resolve() == (ROOT/'results').resolve():
            expected = {'v3':(1437,1517),'NF4':(1418,1515),
                        'RTN-INT4':(1413,1510),'W80':(1417,1506),
                        'LUT-4':(1443,1516),'Mixed-4':(1420,1514)}
            for codec, counts in expected.items():
                q = [r for r in rows if r['codec']==codec]
                check((total(q,'channel_hits'),total(q,'logit_hits'))==counts and
                      total(q,'tokens')==1536, codec+' recorded fidelity')


def test_results(root):
    stages = ['original','fast','triad','fidelity','parity','boundary']
    if (root/'initial').exists():
        stages.append('initial/original')
    for name in stages:
        info = json.loads((root/(name+'_device.json')).read_text())
        check(info['sm']==86 and info['final_allocated_bytes']==0 and
              info['board_peak_mib']<=5632 and int((root/(name+'.teardown_mib.txt')).read_text())<50,name)
        meter = Meter.__new__(Meter)
        meter.samples = [(float(r['time']),float(r['power_w']),int(r['mib']))
                         for r in read(root/(name+'_power.csv'))]
        rows = read(root/(name+'.csv'))
        windows = rows if name in ('original','fast','initial/original') else []
        for r in [info]+windows:
            calc = meter.window(float(r['start']),float(r['end']),int(r['units']))
            for k,v in calc.items():
                check(math.isclose(float(r[k]),v,rel_tol=1e-7,abs_tol=1e-10),(name,k,r[k],v))
        if windows:
            check(sum(int(r['units']) for r in windows)==info['units'],name)
        if name.endswith('original'):
            check(len(rows)==18 and all(float(x['abs_fp32'])==0 for x in rows[:16]),name)
        if name=='fast':
            cells = {(int(r['n']),int(r['k']),int(r['batch']),r['cache'],r['codec'],r['method']):r for r in rows}
            check(len(cells)==len(rows)==450,'sweep coverage')
            for n,k in fast.SHAPES:
                for b in fast.BATCH:
                    for mode in fast.NAMES:
                        for cache in ('hot','flush'):
                            packed,mm,lin = [cells[n,k,b,cache,mode,m] for m in ('packed','matmul','linear')]
                            check(max(float(packed[t]) for t in ('relative_inf','max_vector_l2'))<1e-4,mode)
                            for base,key in ((mm,'vs_matmul'),(lin,'vs_linear')):
                                check(math.isclose(float(base['us'])/float(packed['us']),float(packed[key])),key)
        if name=='parity':
            check(len(rows)==75 and sum(int(r['batch']) for r in rows)==info['units'],name)
        if name=='boundary':
            check(len(rows)==360 and sum(int(r['units']) for r in rows)==info['units'],name)
            check({int(r['batch']) for r in rows}=={3,5,6,7},'intermediate batch sizes')
        if name=='fidelity':
            check(len(rows)==72 and len(read(root/'tiles.csv'))==240,name)
        if name=='triad':
            check(len(rows)==1400 and len(read(root/'training.csv'))==40,name)
            check(all(int(r['rank'])==int(r['anchors']) for r in read(root/'alignment.csv')),'rank')
            check(all(int(r['steps'])<=int(r['budget']) and int(r['write_probes'])<=32 for r in rows),'budget')
        test_claims(root, name, rows)
        print(name,'verified',len(rows))


if __name__=='__main__':
    test_code()
    if sys.argv[1:]!=['--code']:
        test_results(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
