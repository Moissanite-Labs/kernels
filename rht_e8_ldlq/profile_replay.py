"""Controlled replay of the the unrotated baseline linear workload on test token zero."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_DYNAMIC='FALSE',
                  OMP_NUM_THREADS='8', OMP_WAIT_POLICY='ACTIVE',
                  OMP_PROC_BIND='TRUE', GOMP_SPINCOUNT='5000',
                  OMP_PLACES=','.join('{%d,%d}'%(i,i+8) for i in range(8)))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm
from common import check, np, ptr

BITS = {'e12c':12, 'e15c':15, 'e15w':15, 'int2ws':2, 'q2k':3}
NAMES = ['old1','old8','aligned','share','trace','empty','barrier','bulk']
TERMS = ['dispatch','skew','work','offcpu','join']
TRIALS, REPLAY = 11, 3
P, I, Z = ct.c_void_p, ct.c_int, ct.c_size_t


class Matrix(ct.Structure):
    _fields_ = [('rows',Z), ('cols',Z), ('count',Z), ('bits',ct.c_uint),
                ('data',P), ('scale',P), ('coo',P)]


def sample(x):
    q1, med, q3 = np.percentile(x, [25,50,75])
    return dict(median=med, q1=q1, q3=q3, iqr=q3-q1)


def breakdown(traces,names=TERMS):
    out = {}
    for shape in ['all',*dict.fromkeys(cm.SHAPES.values())]:
        idx = [shape in ('all',s) for s in cm.SHAPES.values()]*30
        z = traces[:,:,idx,:]   # round, replay, projection, term
        wall = z.sum(axis=-1)
        slow = wall>100000
        terms = z.sum(axis=(1,2))/z.shape[1]/1e6
        med = np.argsort(terms.sum(axis=1))[len(terms)//2]
        key = 'all' if shape=='all' else 'x'.join(map(str,shape))
        out[key] = dict(
            projection_count=sum(idx), jobs=int(wall.size),
            wall_ms=sample(terms.sum(axis=1)),
            median_round_ms=dict(zip(names,terms[med].tolist())),
            pooled_ms=dict(zip(names,terms.mean(axis=0).tolist())),
            call_us=sample(wall/1e3), call_p99_us=np.percentile(wall/1e3,99),
            calls_over_100us=int(slow.sum()),
            fraction_wall_over_100us=float(wall[slow].sum()/wall.sum()))
    return out


def measure(method, trials=TRIALS, replay=REPLAY):
    dll = ct.CDLL(str(cm.ROOT/'build/profile.so'))
    dll.e8_validate.argtypes = [P,Z,Z,Z]
    dll.e8_validate.restype = ct.c_bool
    dll.profile_capture.argtypes = [P,P,P]
    dll.profile_run.argtypes = [P,I,I,P,P]
    check(dll.init_engine(ptr(cm.book()))==1, 'VNNI / dictionary')
    desc = (Matrix*210)()
    hot = (Matrix*210)()
    plain = (Matrix*210)()
    owners = []
    bits = BITS[method]
    sha = cm.sha(cm.path(method))
    prior = cm.ROOT.parent/'e8-unrotated-baseline'/'results'/'decode.json'
    check(sha==json.loads(prior.read_text())['methods'][method]['sha256'],method)
    for i in range(210):
        layer,j = divmod(i,7)
        name = list(cm.SHAPES)[j]
        m,k = cm.SHAPES[name]
        data, scale, coo = cm.projection(method,layer,name)
        if bits==2:
            data = np.column_stack([data,scale.view('u1').reshape(m,4)])
        owners.append((data,scale,coo))
        desc[i] = Matrix(m,k,len(coo),bits,ptr(data),ptr(scale),ptr(coo))
        if bits>=12:
            check(dll.e8_validate(ct.byref(desc[i]),data.nbytes,m,len(coo)),i)
            # Distinct, resident copies. Restrict the dictionary to one
            # cache line without changing code width or load addresses.
            tiny = np.empty_like(data)
            tiny.fill(0)
            owners.append(tiny)
            hot[i] = plain[i] = desc[i]
            hot[i].data = ptr(tiny)
            plain[i].count = 0
    token = int(np.load(cm.CACHE/'eval.npy')[0,0])
    check(token==1116,'first token')
    offset = cm.OFFSET+cm.HEADER['model.embed_tokens.weight']['data_offsets'][0]
    emb = np.fromfile(cm.MODEL,'<u2',576,offset=offset+2*576*token).astype('<u4')
    emb = (emb<<16).view('<f4')
    norm = np.stack([cm.weight(f'model.layers.{i}.{n}.weight') for i in range(30)
                     for n in ['input_layernorm','post_attention_layernorm']])
    check(dll.profile_capture(desc,ptr(emb),ptr(norm))==1,'capture')
    cases = {name:(desc,i) for i,name in enumerate(NAMES)}
    if bits>=12:
        cases['hot'] = (hot,2)
        cases['no_coo'] = (plain,2)
    rng = np.random.default_rng(20261211)
    records = {name:[] for name in cases}
    tr = np.empty((trials,replay,210,len(TERMS)),np.uint64)
    elapsed = np.empty(1,np.uint64)
    for rep in range(-1,trials):
        for name in rng.permutation(list(cases)):
            weights, mode = cases[name]
            row = []
            for j in range(replay):
                verify = weights is desc
                check(dll.profile_run(weights,mode,int(verify),ptr(elapsed),ptr(tr[rep,j]))==1,
                      (method,name,rep,j))
                row.append(int(elapsed[0]))
            if rep>=0:
                records[name].append(row)
    timing = {n:sample(np.mean(rows,axis=1)/1e6) for n,rows in records.items()}
    rss = cm.rss()
    check(rss<150*1024, ('profile RSS',rss))
    return dict(sha256=sha, token=token, rss_kib=rss, sweep_ns=records,
                sweep_ms=timing, trace=breakdown(tr),
                trace_rounds_ns=tr.sum(axis=(1,2)).tolist())


def main():
    if len(sys.argv)>1:
        print(json.dumps(measure(sys.argv[1]),allow_nan=False))
        return
    check(cm.sha(cm.MODEL)==cm.SHA,'checkpoint')
    info = dict(rounds=TRIALS,replays=REPLAY,seed=20261211,terms=TERMS,
                omp_places=os.environ['OMP_PLACES'],spin_count=5000,methods={})
    for method in BITS:
        load = os.getloadavg()
        payload = subprocess.check_output(
            [sys.executable,'-I','-B',__file__,method],text=True)
        data = json.loads(payload)
        data.update(load_before=load,load_after=os.getloadavg())
        info['methods'][method] = data
        print(method,{n:round(s['median'],3) for n,s in data['sweep_ms'].items()},
              data['trace']['all']['median_round_ms'],flush=True)
    info['rss_kib'] = max(cm.rss(),*(v['rss_kib'] for v in info['methods'].values()))
    cm.writejson(cm.RESULTS/'profile.json',info)


if __name__=='__main__':
    main()
