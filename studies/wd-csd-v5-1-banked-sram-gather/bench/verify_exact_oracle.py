"""Recreate worklists, audit SRAM allocation, enumerate scalar warp requests."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results"
ARMS = ("naive","pad1","xor_swizzle","bronze_dial_only","bronze_dial_plus_paper7")
DIMS = (64,128)
GROUPS = (2,4)
BUDGETS = (32,64,128,256,512,1024)
SCANS = ("column","row")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def matrix():
    for d,g,k,p in itertools.product(DIMS,GROUPS,BUDGETS,("stride","cluster","uniform","prefix")):
        for n in ([k] if p=="prefix" else [8192,131072]):
            yield n,k,d,g,p


def read(name):
    with (DATA/name).open(newline="") as f:
        for row in csv.DictReader(f):
            check(None not in row and None not in row.values(), name)
            yield row


def artifact(name, body, write):
    path = DATA/name
    if write:
        path.write_bytes(body)
    check(path.read_bytes()==body, name+" differs from recomputation")
    return hashlib.sha256(body).hexdigest()


def worklist(n,k,g,pattern,seed):
    rand = random.Random(seed)
    full = (1<<g)-1
    if pattern=="cluster":
        blocks = sorted(rand.sample(range(n//32),k//32))
        shared,owner = rand.choice(blocks),rand.randrange(g)
        bit = []
        for j,b in enumerate(blocks):
            h = owner if j%8 else rand.choice([x for x in range(g) if x!=owner])
            bit.append(full if b==shared else 2**h)
        ids = [32*blocks[i//32]+i%32 for i in range(k)]
        masks = [bit[i//32] for i in range(k)]
    else:
        masks = [full]*k
        if pattern=="uniform":
            ids = sorted(rand.sample(range(n),k))
        elif pattern=="stride":
            ids = [i*n//k for i in range(k)]
        else:
            ids = list(range(n))
    check(len(set(ids))==len(ids)==len(masks)==k and min(ids)>=0 and max(ids)<n, "indices")
    check(all(0<m<=full for m in masks) and full in masks, "coverage")
    return hashlib.sha256(b"".join(x.to_bytes(4,"little") for x in ids+masks)).hexdigest()


def gathers():
    expected = {}
    for case_id,case in enumerate(matrix()):
        n,k,d,g,p = case
        for trial in range(20):
            seed = 100000+100*case_id+trial
            digest = worklist(n,k,g,p,seed)
            for arm in ARMS:
                expected[case+(seed,arm)] = digest
    words = 0
    for r in read("gathers.csv"):
        n,k,d,g = [int(r[a]) for a in ("n","k","d","g")]
        key = (n,k,d,g,r["pattern"],int(r["seed"]),r["arm"])
        check(expected.pop(key)==r["worklist_sha256"], "worklist hash")
        check(int(r["words"])==16*k*d and
              all(float(r[f])==0 for f in ("integer_mismatches","float_mismatches","abs","rel")), key)
        words += int(r["words"])
    check(not expected, "incomplete gathers")
    return words


def rotation_width(d,h):
    # The companion F_h layout rotates each h-column block. Count distinct
    # fields in each bank independently of the digit skew.
    t = math.gcd(d,32)
    check(d>32 and 32%h==h%t==0,"width domain")
    cells = [Counter() for _ in range(32)]
    for start in range(0,32*d,32):
        banks = []
        for j in range(32):
            b = j-j%h+(j+start%d)%h
            banks.append(b)
            cells[b][(start+j)%d] += 1
        check(len(set(banks))==32,"row permutation")
    actual = max(map(len,cells))
    w = (d+h-1)//h
    check(max(max(c.values()) for c in cells)==h and
          actual==(d+h-t+h-1)//h==w+(w*h-d+t<h), ("field width",d,h))
    return actual


def mapped(x,d,arm):
    row,feature = divmod(x,d)
    if arm=="naive":
        return x
    if arm=="pad1":
        return x+row
    if arm=="xor_swizzle":
        return row*d+(feature^(row%32))
    segment,lo = divmod(x,32)
    return 32*segment+(lo+23*segment+31*(segment//32))%32


def passes(addresses):
    # A bank serves all lanes reading the same word in one broadcast.
    return max(Counter(x%32 for x in set(addresses)).values())


def strides():
    pairs = []
    for e in range(11):
        words = [i*(1<<e) for i in range(32)]
        p,b = passes(words),passes(mapped(x,64,ARMS[3]) for x in words)
        check(p==min(1<<e,32) and b==1, e)
        pairs.append([1<<e,p,b])
    check(passes(mapped(32*(i+1),64,ARMS[3]) for i in range(32))==2,"base 32")
    return pairs


@lru_cache(None)
def access(d,tile,arm):
    slots = [[mapped(r*d+c,d,arm) for c in range(d)] for r in range(tile)]
    pitch = (d+(arm=="pad1"))*tile
    addresses = {x for row in slots for x in row}
    check(len(addresses)==d*tile and min(addresses)>=0 and max(addresses)<pitch, "alias")
    check(pitch%32==0,"plane alignment")
    segments = [passes(row[c:c+32]) for row in slots for c in range(0,d,32)]
    columns = [passes(row[c] for row in slots[r:r+32])
               for r in range(0,tile,32) for c in range(d)]
    check(set(segments)=={1} and set(columns)==({32} if arm=="naive" else {1}),
          ("access",d,tile,arm))
    return sum(segments),sum(columns),max(columns)


def configurations(meta):
    result = {}
    missing = set(itertools.product(DIMS,GROUPS,BUDGETS,SCANS,ARMS))
    widths = {d:rotation_width(d,32) for d in DIMS}
    for r in read("occupancy.csv"):
        d,g,k = [int(r[a]) for a in ("d","g","k")]
        scan,arm = r["scan"],r["arm"]
        key = d,g,k,scan,arm
        missing.remove(key)
        page = 2*4*32*32*widths[d]
        check(page==8*32*d and int(r["width"])==widths[d], "page")
        cap = meta["capacity_bytes"]
        # Enumerate admissible page counts instead of using integer division.
        tiles = [s for s in range(32,k+1,32) if 8*d*s<=cap]
        tile = max(tiles) if arm==ARMS[-1] else 32
        byte_count = tile*8*(d+(arm=="pad1"))
        check(tile==int(r["tile"]) and int(r["dynamic"])==byte_count<=cap,"tile")
        blocks = int(r["blocks_per_sm"])
        check(0<blocks<=meta["smem_per_sm"]//byte_count and blocks*g*32<=meta["threads_per_sm"]
              and 0<int(r["regs"])<=255 and int(r["local"])==int(r["static"])==0, "residency")
        check(blocks=={16384:5,16640:5,32768:3,33024:3,65536:1}[byte_count],
              "recorded sm_86 occupancy changed")
        result[key] = tile,byte_count,blocks
    check(not missing, "missing configurations")
    return result


def bank_table(meta,config):
    buf = io.StringIO()
    wr = csv.writer(buf,lineterminator="\n")
    wr.writerow("n k d g pattern scan arm tile bytes blocks_per_sm warps_per_sm tiles_per_cta store_passes_per_warp key_passes_per_warp value_passes_per_warp peak_degree requests_per_warp replays_per_warp passes_per_launch replays_per_launch".split())
    for n,k,d,g,p in matrix():
        for scan,arm in itertools.product(SCANS,ARMS):
            tile,used,resident = config[d,g,k,scan,arm]
            segments,columns,peak = access(d,tile,arm)
            count,tail = divmod(k,tile)
            check(tail==0 and segments%g==0,"partial warp")
            stores = 2*segments*count//g
            keys = (columns if scan=="column" else segments)*count
            vals = segments*count
            requests = (2+2*g)*k*d//(32*g)
            cycles = stores+keys+vals
            extra = cycles-requests
            warps = g*meta["batches"]*meta["kv_heads"]
            check(extra==(31*k*d//32 if scan=="column" and arm=="naive" else 0), "replay")
            wr.writerow([n,k,d,g,p,scan,arm,tile,used,resident,resident*g,count,stores,keys,vals,
                         peak if scan=="column" else 1,requests,extra,cycles*warps,extra*warps])
    return buf.getvalue().encode()


def main(write):
    meta = json.loads((DATA/"hardware.json").read_text())
    check([meta[x] for x in ("batches","kv_heads","capacity_bytes","trials","repeats","warmup",
                             "sms","threads_per_sm","smem_per_sm","spill_free_entries","scalar_lds","scalar_sts")]
          ==[12,8,65536,20,12,3,48,1536,102400,24,296,48], "hardware configuration")
    check("3080 Laptop" in meta["device"] and meta["device"].endswith("8.6"),"board")
    check(set(meta["source_sha256"])=={"bench/build.sh","bench/run_rtx3080_bench.py",
                                     "cuda/wd_csd_v51_banked_gather.cu"},"sources")
    for name,digest in meta["source_sha256"].items():
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name)
    extra = [rotation_width(d,h) for h in (4,8,16) for d in range(33,97) if h%math.gcd(d,32)==0]
    check(len(extra)==178 and rotation_width(35,16)==4, "transfer sweep")
    for d in DIMS:
        for cap in (0,8*32*d-1,8*32*d,65535,65536,65537):
            for k in range(1025):
                pages = min((k+31)//32,cap//(8*32*d))
                check((min(k,32*pages)==k)==((k+31)//32*8*32*d<=cap), "erasure threshold")
    conf = configurations(meta)
    result = dict(gather_words_per_payload=gathers(),integer_mismatches=0,float_mismatches=0,
                  aligned_stride_plain_dial=strides(),width_sweep=len(extra),erasure_cases=2*6*1025,
                  configurations=len(conf),bank_rows=1680,
                  banks_sha256=artifact("banks.csv",bank_table(meta,conf),write))
    print(json.dumps(result,sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    main(ap.parse_args().write)
