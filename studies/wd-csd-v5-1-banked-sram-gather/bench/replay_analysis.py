"""Exact paired statistics and NVML integration. Read-only unless --write."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import random
import struct

DATA = Path(__file__).resolve().parents[1]/"results"
ARMS = ("naive","pad1","xor_swizzle","bronze_dial_only","bronze_dial_plus_paper7")
KEY = "n k d g pattern scan".split()
SCANS = ("column","row")
TRIALS = 20


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(body):
    return hashlib.sha256(body).hexdigest()


def csv_bytes(rows):
    out = io.StringIO()
    wr = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    return out.getvalue().encode()


def matrix():
    for d,g,k in itertools.product((64,128),(2,4),(32,64,128,256,512,1024)):
        for p in ("stride","cluster","uniform","prefix"):
            for n in ([k] if p=="prefix" else [8192,131072]):
                yield n,k,d,g,p


def paired_data():
    observed = defaultdict(dict)
    worst = {"abs":0.0,"rel":0.0}
    errors = {}
    cases = list(matrix())
    expected = list(itertools.product(range(len(cases)),range(TRIALS)))
    random.Random(2331).shuffle(expected)
    with (DATA/"timings.csv").open(newline="") as f:
        records = csv.DictReader(f)
        for ci,t in expected:
            seed = 100000+100*ci+t
            for row in (t%2,1-t%2):
                key = cases[ci]+(SCANS[row],)
                group = observed[key]
                sequence = list(ARMS)
                random.Random(900000+ci*100+10*row+t//5).shuffle(sequence)
                for pos in range(5):
                    r = next(records)
                    arm = sequence[(pos+t)%5]
                    check([r[x] for x in KEY]==list(map(str,key)) and
                          (int(r["seed"]),int(r["position"]),r["arm"],int(r["reps"]))==
                          (seed,pos,arm,12) and None not in r, ("pairing",key,seed,arm))
                    ms = float.fromhex(r["event_ms_hex"])
                    check(0<ms<1e5 and struct.unpack("f",struct.pack("f",ms))[0]==ms
                          and ms.hex()==r["event_ms_hex"], "invalid event")
                    check((t,arm) not in group and int(r["arm_bit_mismatches"])==0, "arm mismatch")
                    group[t,arm] = F(ms)*1000/12
                    err = float(r["abs"]),float(r["rel"])
                    check(0<=err[0]<1e-5 and 0<=err[1]<math.inf and
                          errors.setdefault((key,t),err)==err,"numerical verification")
                    for field,value in zip(("abs","rel"),err):
                        worst[field] = max(worst[field],value)
        check(next(records,None) is None and len(observed)==336 and
              all(len(group)==100 for group in observed.values()), "extra or missing data")
    witnesses = json.loads((DATA/"error_witnesses.json").read_text())
    for index,field in enumerate(("abs","rel")):
        w = witnesses[field]
        n,k,d,g,p = w["case"]
        ci = cases.index((n,k,d,g,p))
        key = (n,k,d,g,p,w["scan"])
        trial = w["seed"]-100000-100*ci
        check(errors[key,trial][index]==worst[field] and w["arms"]==5,"extremal input")
        coord = w["batch_kv_head_feature"]
        check(len(coord)==4 and all(0<=i<m for i,m in zip(coord,(12,8,g,d))),"coordinate")
        got,ref = w["observed"],w["reference"]
        check(struct.unpack("f",struct.pack("f",got))[0]==got and math.isfinite(ref),"values")
        discrepancy = abs(got-ref)
        if field=="rel":
            discrepancy /= abs(ref)
        check(worst[field]==discrepancy==w["difference"],"extreme value")
    return observed,worst


def quartiles(values):
    ordered = sorted(values)
    def quantile(n):
        i,r = divmod((len(values)-1)*n,4)
        return ordered[i]+(ordered[i+1]-ordered[i])*F(r,4)
    lo,med,hi = map(quantile,(1,2,3))
    return lo,med,hi,hi-lo


@lru_cache(None)
def distribution(ranks):
    # Coefficients of the product of (1 + x^rank), using doubled midranks.
    ways = [1]
    for r in ranks:
        old = len(ways)
        ways.extend([0]*r)
        for i in range(old-1,-1,-1):
            ways[i+r] += ways[i]
    check(sum(ways)==2**len(ranks) and ways==ways[::-1], "rank distribution")
    return ways


def tests(diffs):
    pos,neg = sum(v>0 for v in diffs),sum(v<0 for v in diffs)
    n = pos+neg
    tail = sum(math.comb(n,i) for i in range(min(pos,neg)+1))
    sign = min(F(1),F(2*tail,2**n))
    ranks = {}
    ordered = []
    for x,multiplicity in sorted(Counter(abs(x) for x in diffs if x).items()):
        ranks[x] = 2*len(ordered)+multiplicity+1
        ordered.extend([ranks[x]]*multiplicity)
    plus = sum(ranks[x] for x in diffs if x>0)
    rank_tail = min(plus,sum(ordered)-plus)
    w = min(F(1),F(2*sum(distribution(tuple(ordered))[:rank_tail+1]),2**n))
    return dict(positive=pos,negative=neg,zero=len(diffs)-n,w_plus=F(plus,2),
                sign_p=sign,wilcoxon_p=w)


def holm(rows):
    # One family across both tests, all contrasts, both schedules and every input.
    family = [(r[p],i,p) for i,r in enumerate(rows) for p in ("sign_p","wilcoxon_p")]
    previous = F(0)
    for j,(p,i,name) in enumerate(sorted(family)):
        previous = max(previous,min(F(1),(len(family)-j)*p))
        rows[i][name+"_holm"] = previous
    return len(family)


def statistics(data):
    arm_rows,contrasts = [],[]
    for key,group in sorted(data.items()):
        fields = dict(zip(KEY,key))
        values = {arm:[group[t,arm] for t in range(TRIALS)] for arm in ARMS}
        for arm,x in values.items():
            q1,median,q3,iqr = quartiles(x)
            arm_rows.append(dict(**fields,arm=arm,q1_us=q1,median_us=median,q3_us=q3,
                                 iqr_us=iqr,median_us_decimal=f"{float(median):.6f}"))
        for index in (3,4):
            target = ARMS[index]
            for base in ARMS[:index]:
                pairs = list(zip(values[base],values[target]))
                diff = [a-b for a,b in pairs]
                ratios = [a/b for a,b in pairs]
                lo,med,hi,iqr = quartiles(diff)
                speed = quartiles(ratios)[1]
                contrasts.append(dict(**fields,target=target,baseline=base,
                                      q1_delta_us=lo,median_delta_us=med,q3_delta_us=hi,
                                      iqr_delta_us=iqr,median_ratio=speed,
                                      delta_us=f"{float(med):.6f}",speedup=f"{float(speed):.6f}",
                                      **tests(diff)))
    family = holm(contrasts)
    tally = defaultdict(Counter)
    for r in contrasts:
        reject = max(r["sign_p_holm"],r["wilcoxon_p_holm"])<=F(1,20)
        direction = r["median_delta_us"]
        rank_direction = 4*r["w_plus"]-(TRIALS-r["zero"])*(TRIALS-r["zero"]+1)
        label = "tie"
        if reject and direction*rank_direction>0:
            label = "win" if direction>0 else "loss"
        r["decision"] = label
        for scope in ("all",r["scan"]):
            tally["/".join((r["target"],r["baseline"],scope))][label]+=1
    counts = {k:{outcome:c[outcome] for outcome in ("win","tie","loss")} for k,c in tally.items()}
    return arm_rows,contrasts,family,counts


def crossover(pairs):
    grouped = defaultdict(list)
    keys = ("d","g","k","scan","target","baseline")
    for r in pairs:
        grouped[tuple(r[x] for x in keys)].append(r)
    result = []
    for key,rows in sorted(grouped.items()):
        check(len(rows)==7, "crossover coverage")
        counts = Counter(r["decision"] for r in rows)
        ratios = [r["median_ratio"] for r in rows]
        result.append(dict(zip(keys,key),win=counts["win"],tie=counts["tie"],loss=counts["loss"],
                           min_ratio=min(ratios),max_ratio=max(ratios)))
    return result


def integrate(window):
    # Timestamps are monotonic nanoseconds. Linearly interpolate at both
    # endpoints, then integrate the clipped trapezoids exactly in mW*ns.
    start,end,samples = window["start_ns"],window["end_ns"],window["samples"]
    check(len(samples)>100 and samples[0][0]<=start<end<=samples[-1][0] and
          end-start>=2_000_000_000, "meter coverage")
    check(all(len(s)==4 and all(type(v) is int for v in s) and
              0<s[1]<300000 and s[2]>0 and 0<s[3]<110 for s in samples),"meter reading")
    total = F(0)
    for a,b in itertools.pairwise(samples):
        dt = b[0]-a[0]
        check(0<dt<100_000_000, "timestamp gap")
        l,r = max(a[0],start)-a[0],min(b[0],end)-a[0]
        if r>l:
            total += (r-l)*(a[1]+F((b[1]-a[1])*(l+r),2*dt))
    return total/10**12,F(end-start,10**9)


def energy_rows():
    windows = json.loads((DATA/"nvml.json").read_text())
    expected = set(itertools.product([(131072,1024,128,4,"cluster","column"),
                                      (1024,1024,64,4,"prefix","row")],ARMS))
    rows = []
    cases = list(matrix())
    prev = 0
    for w in windows:
        fields = {field:w[field] for field in KEY}
        key = tuple(fields.values())
        expected.remove((key,w["arm"]))
        check(w["seed"]==100000+100*cases.index(key[:-1]) and prev<w["start_ns"] and
              type(w["launches"]) is int and w["launches"]>0 and w["launches"]%64==0, "window")
        prev = w["end_ns"]
        j,s = integrate(w)
        # Twelve independent queries each covering eight KV groups per launch.
        tokens = w["launches"]*12
        metrics = dict(seconds=s,energy_j=j,nvml_avg_power_w=j/s,energy_j_per_tok=j/tokens,
                       energy_tok_per_j=tokens/j,energy_wh_run=j/3600)
        rows.append(dict(**fields,arm=w["arm"],launches=w["launches"],tokens=tokens,
                         samples=len(w["samples"]),energy_j_exact=j,
                         **{name:format(float(v),".15g") for name,v in metrics.items()}))
    check(not expected, "missing meter windows")
    return rows


def self_check():
    check(tests([0]*20)["wilcoxon_p"]==1,"zeros")
    check(tests([1]*20)["sign_p"]==tests([-1]*20)["wilcoxon_p"]==F(1,524288),"unanimous")
    check(tests([1,1,-2,0])["wilcoxon_p"]==1,"ties")
    for d in itertools.product((-1,0,1,2),repeat=4):
        ranks = [1+sum(abs(y)<abs(x) for y in d if y)+F(sum(abs(y)==abs(x) for y in d)-1,2)
                 for x in d if x]
        score = abs(sum(r*(1 if x>0 else -1) for r,x in zip(ranks,filter(bool,d))))
        extreme = sum(abs(sum(a*b for a,b in zip(ranks,signs)))>=score
                      for signs in itertools.product((-1,1),repeat=len(ranks)))
        check(tests(d)["wilcoxon_p"]==F(extreme,1<<len(ranks)), "enumerated ranks")
    sample = [dict(sign_p=F(1,100),wilcoxon_p=F(1,50)),
              dict(sign_p=F(1,50),wilcoxon_p=F(1))]
    holm(sample)
    check([r[x] for r in sample for x in ("sign_p_holm","wilcoxon_p_holm")]==
          [F(1,25),F(3,50),F(3,50),F(1)],"Holm")
    check(quartiles(list(map(F,range(20))))==(F(19,4),F(19,2),F(57,4),F(19,2)), "IQR")


def main(write):
    self_check()
    data,worst = paired_data()
    arms,pairs,family,counts = statistics(data)
    energy = energy_rows()
    hashes = {name:digest((DATA/name).read_bytes()) for name in
              ("hardware.json","occupancy.csv","gathers.csv","timings.csv","nvml.json","banks.csv","error_witnesses.json")}
    def verify(name,body):
        path = DATA/name
        if write:
            path.write_bytes(body)
        check(path.read_bytes()==body,name+" differs from recomputation")
        hashes[name] = digest(body)
    for name,rows in (("latency.csv",arms),("paired.csv",pairs),("crossover.csv",crossover(pairs)),("energy.csv",energy)):
        verify(name,csv_bytes(rows))
    result = dict(regimes=len(data),timings=len(data)*TRIALS*5,paired_trials=TRIALS,
                  comparisons=len(pairs),holm_family=family,max_error=worst,counts=counts,
                  windows=len(energy),samples=sum(r["samples"] for r in energy),
                  arm_bit_mismatches=0,sha256=dict(hashes))
    text = json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n"
    verify("mode_checks.json",text.encode())
    print(text,end="")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    main(ap.parse_args().write)
