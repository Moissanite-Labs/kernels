"""Guarded rerun of the two extremal cases, retaining the individual values."""
import csv
import importlib.util
import os
from pathlib import Path


def main():
    if os.environ.get("ALETHEIA_RESOURCE_GUARD_ACTIVE")!="1":
        raise RuntimeError("use the guarded launcher")
    import numpy as np
    path = Path(__file__).resolve().with_name("run_rtx3080_bench.py")
    spec = importlib.util.spec_from_file_location("runner",path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.np = np
    runner.lib = runner.configure_library()
    data = runner.TEMP/"raw"
    with (data/"timings.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    count = 2*runner.H*131072*128
    fp = np.random.default_rng(runner.SEED).standard_normal(count,dtype=np.float32)
    tags = np.arange(count,dtype=np.uint32)
    v = np.empty(5,dtype=np.int32)
    runner.checked(runner.lib.initialize(runner.pointer(fp),runner.pointer(tags),runner.pointer(v)))
    evidence = {}
    try:
        for field in ("abs","rel"):
            r = max(records,key=lambda x:float(x[field]))
            case = n,k,d,g,p = tuple(int(r[name]) for name in ("n","k","d","g"))+(r["pattern"],)
            seed = int(r["seed"])
            idx,mask,q,_ = runner.inputs(case,seed)
            _,_,ref = runner.reference(case,idx,mask,q,fp,tags)
            scan = runner.SCANS.index(r["scan"])
            for a in range(5):
                runner.launch(a,d,k,scan,0,out=v)
                got = np.empty_like(q)
                runner.launch(a,d,k,scan,4,out=got)
                err = runner.delta(got,ref)
                runner.require(err==(float(r["abs"]),float(r["rel"])), "maxima changed")
                if a==0:
                    base = got
                runner.require(np.array_equal(base.view(np.uint32),got.view(np.uint32)),"arm mismatch")
            diff = np.abs(got-ref)
            if field=="rel":
                diff = np.divide(diff,np.abs(ref),out=np.zeros_like(diff),where=ref!=0)
            coord = np.unravel_index(diff.argmax(),diff.shape)
            evidence[field] = dict(case=list(case),seed=seed,scan=r["scan"],
                                   batch_kv_head_feature=list(map(int,coord)),
                                   reference=float(ref[coord]),observed=float(got[coord]),
                                   difference=float(diff[coord]),arms=5)
    finally:
        runner.checked(runner.lib.release())
    runner.save(data/"error_witnesses.json",evidence)
    print(evidence)


if __name__=="__main__":
    main()
