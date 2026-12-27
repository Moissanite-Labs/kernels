"""Guarded hardware run. The two replay programs have no GPU dependencies."""
import argparse
import csv
import ctypes as ct
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
TEMP = Path.home() / ".cache/aletheia-snaps/gpu_wdcsd_v51"
H, B, CAP = 8, 12, 65536
TRIALS, WARM, REPS = 20, 3, 12
SEED = 6324
ARMS = ("naive", "pad1", "xor_swizzle", "bronze_dial_only", "bronze_dial_plus_paper7")
PATTERNS = ("stride", "cluster", "uniform", "prefix")
SCANS = ("column", "row")
KS = (32, 64, 128, 256, 512, 1024)
POINTER = ct.c_void_p


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def cases():
    for d, g, k, pattern in itertools.product((64, 128), (2, 4), KS, PATTERNS):
        for n in ((k,) if pattern == "prefix" else (8192, 131072)):
            yield n, k, d, g, pattern


def width(d):
    t = math.gcd(32, d)
    w = (d+31)//32
    return w + int(w*32-d+t < 32)


def tile_size(a, d, k):
    pages = min((k+31)//32, CAP//(8*32*32*width(d)))
    return pages*32 if a == 4 else 32


def selection(n, k, g, pattern, seed):
    rng = random.Random(seed)
    all_heads = (1 << g)-1
    if pattern == "cluster":
        # A common 32-token anchor and head-private survivors. The most
        # active head gets seven of each eight remaining clusters.
        blocks = sorted(rng.sample(range(n//32), k//32))
        anchor = rng.choice(blocks)
        heavy = rng.randrange(g)
        other = [i for i in range(g) if i != heavy]
        ids, masks = [], []
        for i, b in enumerate(blocks):
            h = heavy if i % 8 else rng.choice(other)
            ids.extend(range(32*b, 32*b+32))
            masks.extend([all_heads if b == anchor else 1 << h]*32)
        return ids, masks
    if pattern == "uniform":
        ids = sorted(rng.sample(range(n), k))
    elif pattern == "stride":
        ids = list(range(0, n, n//k))
    else:
        ids = list(range(k))
    return ids, [all_heads]*k


def checked(code):
    require(code == 0, f"CUDA status {code}")


def pointer(x):
    return POINTER(x.ctypes.data)


def configure_library():
    lib = ct.CDLL(str(TEMP / "gather.so"))
    lib.initialize.argtypes = [POINTER]*3
    lib.prepare.argtypes = [ct.c_int]*4 + [POINTER]*3
    lib.launch.argtypes = [ct.c_int]*6 + [POINTER]
    lib.release.argtypes = []
    return lib


def launch(a, d, k, row, mode, reps=1, out=None):
    checked(lib.launch(min(a, 3), d, row, tile_size(a, d, k), mode, reps,
                       None if out is None else pointer(out)))


def inputs(case, seed):
    n, k, d, g, pattern = case
    ids, masks = selection(n, k, g, pattern, seed)
    digest = hashlib.sha256(struct.pack(f"<{2*k}I", *(ids+masks))).hexdigest()
    q = np.random.default_rng(seed).standard_normal((B,H,g,d), dtype=np.float32)
    idx, mask = np.array(ids, dtype=np.int32), np.array(masks, dtype=np.int32)
    checked(lib.prepare(n, k, g, d, pointer(idx), pointer(mask), pointer(q)))
    return idx, mask, q, digest


def reference(case, idx, mask, q, fp, tags):
    n, k, d, g, _ = case
    def gather(buf):
        return np.take(buf[:2*H*n*d].reshape(2,H,n,d), idx, axis=2)
    kv = gather(fp).astype(np.float64)
    tag = gather(tags)
    # Direct dense softmax over the specified per-head subset in binary64.
    scores = np.matmul(q.astype(np.float64), kv[0].transpose(0,2,1))/math.sqrt(d)
    active = ((mask[None,:] >> np.arange(g)[:,None]) & 1) != 0
    scores = np.where(active, scores, -np.inf)
    w = np.exp(scores - scores.max(axis=-1, keepdims=True))
    out = np.matmul(w / w.sum(axis=-1, keepdims=True), kv[1])
    return kv, tag, out


def delta(got, ref):
    error = np.abs(got-ref)
    rel = np.zeros_like(error)
    np.divide(error, np.abs(ref), where=ref != 0, out=rel)
    require(not np.any((ref == 0) & (error != 0)), "nonzero result at zero reference")
    return float(error.max()), float(rel.max())


def order(case_id, trial, row):
    perm = list(range(5))
    random.Random(900000+case_id*100+10*row+trial//5).shuffle(perm)
    off = trial%5
    return perm[off:] + perm[:off]


def run_trial(case, case_id, trial, fp, tags, wr, gw, config):
    n, k, d, g, pattern = case
    seed = 100000 + 100*case_id + trial
    idx, mask, q, digest = inputs(case, seed)
    kv, tag, ref = reference(case, idx, mask, q, fp, tags)
    key = [n,k,d,g,pattern,seed]
    # One dump of every unique plane for both schedules. They share stage().
    for a in range(5):
        if trial == 0:
            for row in (0,1):
                v = np.empty(5, dtype=np.int32)
                launch(a,d,k,row,0,out=v)
                config[(d,g,k,row,a)] = list(map(int,v))
        raw = np.empty_like(tag)
        launch(a,d,k,0,1,out=raw)
        fp_err = delta(raw.view(np.float32), kv)
        float_bits = int(np.count_nonzero(raw != kv.astype(np.float32).view(np.uint32)))
        raw.fill(0xffffffff)
        launch(a,d,k,0,2,out=raw)
        bad = int(np.count_nonzero(raw != tag))
        require(bad == float_bits == 0 and fp_err == (0,0), (key,a,bad,float_bits,fp_err))
        gw.writerow(key+[ARMS[a],digest,raw.size,bad,float_bits,*fp_err])
    for row in (trial%2, 1-trial%2):
        perm = order(case_id, trial, row)
        base = None
        for pos,a in enumerate(perm):
            # Each event pair spans a batch of identical launches.
            elapsed = np.empty(1, dtype=np.float32)
            launch(a,d,k,row,5,WARM)
            launch(a,d,k,row,3,REPS,elapsed)
            ms = float(elapsed[0])
            require(math.isfinite(ms) and ms>0, "event")
            got = np.empty_like(q)
            launch(a,d,k,row,4,out=got)
            err = delta(got,ref)
            if base is None:
                base = got
            bits = int(np.count_nonzero(got.view(np.uint32) != base.view(np.uint32)))
            require(bits == 0 and err[0] < 1e-5 and math.isfinite(err[1]), (key,a,bits,err))
            wr.writerow(key+[SCANS[row],pos,ARMS[a],REPS,ms.hex(),*err,bits])


def energy(case, case_id, a, row, handle):
    n,k,d,g,pattern = case
    seed = 100000+case_id*100
    inputs(case, seed)
    samples, errors = [], []
    stop, ready = threading.Event(), threading.Event()
    def sampler():
        try:
            while not stop.is_set():
                mw = nv.nvmlDeviceGetPowerUsage(handle)
                ts = time.perf_counter_ns()
                samples.append([ts,mw,nv.nvmlDeviceGetClockInfo(handle,1),
                                nv.nvmlDeviceGetTemperature(handle,0)])
                ready.set()
                stop.wait(.01)
        except Exception as exc:
            errors.append(str(exc))
            ready.set()
    def sustain(ns):
        start = time.perf_counter_ns()
        count = 0
        while time.perf_counter_ns()-start < ns:
            launch(a,d,k,row,5,64)
            count += 64
        return start, time.perf_counter_ns(), count
    sustain(1_200_000_000)
    worker = threading.Thread(target=sampler, daemon=True)
    worker.start()
    try:
        require(ready.wait(2) and not errors, errors)
        begin,end,count = sustain(2_000_000_000)
        time.sleep(.05)
    finally:
        stop.set()
        worker.join(2)
    require(not worker.is_alive() and not errors and len(samples)>100 and
            samples[0][0]<=begin<end<=samples[-1][0], (errors,len(samples)))
    return dict(n=n,k=k,d=d,g=g,pattern=pattern,seed=seed,arm=ARMS[a],scan=SCANS[row],
                start_ns=begin,end_ns=end,launches=count,samples=samples)


def hardware():
    def output(*cmd):
        return subprocess.check_output(cmd, text=True, timeout=20).strip()
    device = output("nvidia-smi","--query-gpu=name,driver_version,memory.total,compute_cap",
                    "--format=csv,noheader,nounits")
    require("3080 Laptop" in device and device.endswith("8.6"), device)
    source = ROOT/"cuda/wd_csd_v51_banked_gather.cu"
    require(sha(source) == (TEMP/"built.sha").read_text().strip(), "rebuild required")
    sass = output("cuobjdump","-sass",str(TEMP/"gather.so"))
    ops = re.findall(r"\b(?:LDS|STS)\b(?:\.\w+)*",sass)
    require(set(ops)=={"LDS","STS"}, "non-scalar or missing shared operation")
    report = (TEMP/"ptxas.log").read_text()
    require(report.count("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")==24, "spills")
    return dict(device=device,compiler=output("nvcc","--version").splitlines()[-2],
                host=output("gcc","-dumpfullversion"),numpy=np.__version__,python=sys.version.split()[0],
                meter="nvidia-ml-py 13.620.70",binary_sha256=sha(TEMP/"gather.so"),
                source_sha256={str(f.relative_to(ROOT)):sha(f) for f in
                               [source,ROOT/"bench/build.sh",Path(__file__).resolve()]},
                scalar_lds=ops.count("LDS"),scalar_sts=ops.count("STS"),spill_free_entries=24,
                batches=B,kv_heads=H,cache_seed=SEED,warmup=WARM,repeats=REPS,trials=TRIALS,
                capacity_bytes=CAP,start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))


def run(smoke):
    dest = TEMP/("smoke" if smoke else "raw")
    dest.mkdir(exist_ok=smoke)
    meta = hardware()
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    require("3080 Laptop" in str(nv.nvmlDeviceGetName(handle)), "meter device")
    count = 2*H*131072*128
    fp = np.random.default_rng(SEED).standard_normal(count,dtype=np.float32)
    tags = np.arange(count,dtype=np.uint32)
    v = np.empty(5, dtype=np.int32)
    checked(lib.initialize(pointer(fp),pointer(tags),pointer(v)))
    try:
        meta.update(zip(("sms","threads_per_sm","smem_per_sm","optin_bytes","runtime"),map(int,v)))
        save(dest/"hardware.json", meta)
        print(meta,flush=True)
        config = {}
        matrix = list(cases())
        jobs = [(i,trial) for i in range(len(matrix)) for trial in range(TRIALS)]
        random.Random(2331).shuffle(jobs)
        if smoke:
            jobs = [(matrix.index(c),0) for c in [(8192,32,64,2,"stride"),
                    (131072,1024,128,4,"cluster"),(1024,1024,64,4,"prefix")]]
        started = time.monotonic()
        with (dest/"timings.csv").open("w",newline="") as f, (dest/"gathers.csv").open("w",newline="") as gf:
            wr,gw = (csv.writer(file,lineterminator="\n") for file in (f,gf))
            key = ["n","k","d","g","pattern","seed"]
            wr.writerow(key+["scan","position","arm","reps","event_ms_hex","abs","rel","arm_bit_mismatches"])
            gw.writerow(key+["arm","worklist_sha256","words","integer_mismatches","float_mismatches","abs","rel"])
            # Set the opt-in shared memory attribute before any shuffled job.
            for d in (64,128):
                inputs((32,32,d,4,"prefix"),SEED)
                for row in (0,1):
                    launch(3,d,32,row,0,out=v)
            for step,(i,trial) in enumerate(jobs,1):
                run_trial(matrix[i],i,trial,fp,tags,wr,gw,config)
                if step%200 == 0 or step==len(jobs):
                    print(step,len(jobs),round(time.monotonic()-started,2),"s",flush=True)
        with (dest/"occupancy.csv").open("w",newline="") as f:
            wr = csv.writer(f,lineterminator="\n")
            wr.writerow(["d","g","k","scan","arm","width","tile","dynamic","regs","local","static","blocks_per_sm"])
            for (d,g,k,row,a),record in sorted(config.items()):
                wr.writerow([d,g,k,SCANS[row],ARMS[a],width(d),tile_size(a,d,k),*record])
        windows = []
        measurements = [(matrix.index(case),a,row) for case,row in
                        [((131072,1024,128,4,"cluster"),0),((1024,1024,64,4,"prefix"),1)]
                        for a in range(5)]
        random.Random(7231).shuffle(measurements)
        for i,a,row in measurements[:1 if smoke else None]:
            windows.append(energy(matrix[i],i,a,row,handle))
            print(matrix[i],ARMS[a],windows[-1]["launches"],"launches",flush=True)
        save(dest/"nvml.json", windows)
    finally:
        checked(lib.release())
        nv.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    require(os.environ.get("ALETHEIA_RESOURCE_GUARD_ACTIVE")=="1" and
            os.environ.get("OMP_NUM_THREADS")=="4", "use the guarded launcher")
    import numpy as np
    sys.path.insert(0,str(TEMP/"meter"))
    import pynvml as nv
    lib = configure_library()
    run(args.smoke)
