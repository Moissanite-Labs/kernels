"""Full the unrotated baseline decoder replay with optional wall-only region tracing."""
import ctypes as ct
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_replay import cm, check, np, ptr, sample, breakdown, I, P, Z
old = cm.ROOT.parent/'e8-unrotated-baseline'
sys.path.insert(0,str(old))
import decode as original

STEPS, ROUNDS, REGIONS = 14, 5, 211
TERMS = ['dispatch','skew','typical_work','excess','join']
MODES = ['old1','old8','wall8']


def model_data():
    # Avoid allocating a second full-size copy of the tied embedding.
    table = np.empty((original.V,original.D),'<u4')
    with cm.MODEL.open('rb') as f:
        f.seek(cm.OFFSET+cm.HEADER['model.embed_tokens.weight']['data_offsets'][0])
        for j in range(0,len(table),256):
            rows = table[j:j+256]
            rows[:] = np.fromfile(f,'<u2',rows.size).reshape(rows.shape)
    table <<= 16
    norm = np.stack([cm.weight(f'model.layers.{i}.{n}.weight') for i in range(30)
                     for n in ['input_layernorm','post_attention_layernorm']]
                    +[cm.weight('model.norm.weight')])
    theta = np.outer(np.arange(original.T), 100000.**(-np.arange(32)/32))
    trig = np.column_stack((np.cos(theta),np.sin(theta))).astype('<f4')
    return table.view('<f4'),norm,trig


def measure(method):
    check(cm.sha(cm.MODEL)==cm.SHA,'checkpoint')
    previous = json.loads((old/'results/decode.json').read_text())['methods'][method]
    check(cm.sha(cm.path(method))==previous['sha256'],method)
    dll = ct.CDLL(str(cm.ROOT/'build/profile_full.so'))
    dll.init_engine.argtypes = [P]
    dll.e8_validate.argtypes = [P,Z,Z,Z]
    dll.e8_validate.restype = ct.c_bool
    dll.generate.argtypes = [P,P,I,I,I,P,P,P,P,P]
    dll.profile_reset.argtypes = [P,I]
    check(dll.init_engine(ptr(cm.book()))==1,'VNNI / dictionary')
    shared = model_data()
    owners,desc = original.matrices(dll,method)
    model = original.Model(*map(ptr,shared),ct.addressof(desc))
    prompt = np.load(cm.CACHE/'eval.npy')[0,:2].astype('<i4')
    cache = np.empty((30,2,128,192),np.float32)
    logits = np.empty((STEPS,49152),np.float32)
    ids = np.empty(STEPS,np.int32)
    times = np.empty((STEPS,2),np.uint64)
    traces = np.empty((ROUNDS,STEPS-2,210,len(TERMS)),np.uint64)
    log = np.zeros((1+STEPS*REGIONS,len(TERMS)),np.uint64)
    records = {n:[] for n in MODES}
    rng = np.random.default_rng(20261211)
    for rep in range(-1,ROUNDS):
        for mode in rng.permutation(MODES):
            nth = 1 if mode=='old1' else 8
            trace = mode=='wall8'
            dll.profile_reset(ptr(log) if trace else None,len(log))
            before = resource.getrusage(resource.RUSAGE_SELF)
            ok = dll.generate(ct.byref(model),ptr(prompt),2,STEPS,nth,ptr(cache),
                              ptr(logits),ptr(ids),None,ptr(times))
            after = resource.getrusage(resource.RUSAGE_SELF)
            check(ok==1 and dll.profile_count()==(len(log) if trace else 0),
                  (mode,ok,dll.profile_count(),len(log)))
            check(original.digest(logits)==previous['full_logits_sha256'],'W3B logits')
            if trace:
                tr = log[1:].reshape(STEPS,REGIONS,-1)[2:,:210,:]
                check(np.all(tr.sum(axis=(1,2))<=times[2:,0]),'time attribution')
                traces[rep]=tr
            if rep>=0:
                records[mode].append(dict(ns=times[2:].tolist(),
                    nivcsw=after.ru_nivcsw-before.ru_nivcsw,
                    nvcsw=after.ru_nvcsw-before.ru_nvcsw))
    summary = {}
    for mode, rows in records.items():
        ms = np.array([r['ns'] for r in rows]).mean(axis=1)/1e6
        summary[mode] = dict(linear_ms=sample(ms[:,0]), full_ms=sample(ms[:,1]),
                             involuntary=sample([r['nivcsw'] for r in rows]),
                             voluntary=sample([r['nvcsw'] for r in rows]))
    rss = cm.rss()
    check(rss<220*1024,('profile RSS',rss))
    return dict(rss_kib=rss,sha256=previous['sha256'],summary=summary,
                trials=records,trace=breakdown(traces,TERMS),
                logits_sha256=previous['full_logits_sha256'],
                trace_rounds_ns=traces.sum(axis=(1,2)).tolist())


def main():
    if len(sys.argv)>1:
        print(json.dumps(measure(sys.argv[1]),allow_nan=False))
        return
    info = dict(prompt=[1116,446],steps=STEPS,rounds=ROUNDS,seed=20261211,terms=TERMS,
                omp_places=os.environ['OMP_PLACES'],spin_count=5000,methods={})
    for method in ('e12c','e15c','int2ws','q2k','e15w'):
        load = os.getloadavg()
        payload = subprocess.check_output(
            [sys.executable,'-I','-B',__file__,method],text=True)
        data = json.loads(payload)
        data.update(load_before=load,load_after=os.getloadavg())
        info['methods'][method] = data
        print(method,{n:round(s['linear_ms']['median'],3) for n,s in data['summary'].items()},
              data['trace']['all']['pooled_ms'],flush=True)
    info['rss_kib'] = max(cm.rss(),*(v['rss_kib'] for v in info['methods'].values()))
    cm.writejson(cm.RESULTS/'profile_full.json',info)


if __name__=='__main__':
    main()
