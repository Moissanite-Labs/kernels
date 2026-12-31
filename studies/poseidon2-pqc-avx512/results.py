"""Validate raw samples, aggregate exact fractions, render the local report."""
import csv
import json
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "benchmarks"
REPORT = ROOT / "REPORT.md"
NAMES = {"bb16": "BB16", "bb24": "BB24/20", "bb24_p3": "BB24/21",
         "kb16": "KB16", "kb24": "KB24", "m31_16": "M31-16", "m31_24": "M31-24",
         "kem3": "ML-KEM-768", "kem4": "ML-KEM-1024", "dsa65": "ML-DSA-65",
         "dsa87": "ML-DSA-87", "round44": "g=95232", "round16": "g=261888", "round": "both"}
LABELS = {"batch4096":"batch", "layer4096":"4k leaves", "layer65536":"64k leaves",
          "single":"single", "pipeline":"pipeline", "polyvec":"PolyVec",
          "power2":"Power2Round", "norm":"PolyChkNorm", "makehint":"MakeHint",
          "usehint":"UseHint", "decompose":"Decompose"}


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_csv(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (OUT/name).open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def expected():
    shapes = {}
    trio = ("scalar", "eager", "delayed")
    for p in json.loads((ROOT/"params.json").read_text()):
        for w in ("single", "batch4096", "layer4096", "layer65536"):
            shapes[p["name"], w] = trio
    for name in ("kem3", "kem4", "dsa65", "dsa87"):
        shapes[name, "polyvec"] = trio
    for name in ("round44", "round16"):
        shapes[name, "pipeline"] = ("scalar", "eager", "fast")
    for w in ("power2", "norm", "decompose", "makehint", "usehint"):
        for name in (("round",) if w in ("power2", "norm") else ("round44", "round16")):
            shapes[name, w] = trio if w == "makehint" else ("scalar", "avx512")
    return shapes


def group_samples(meta):
    grouped = defaultdict(list)
    shapes = expected()
    for row in read_csv("raw.csv"):
        job = (row.pop("case"), row.pop("workload"))
        key = (*job, row.pop("variant"))
        r = {k: int(v) for k, v in row.items()}
        check(job in shapes and key[2] in shapes[job], key)
        size = {"batch4096": 4096, "layer4096": 2048, "layer65536": 32768}.get(job[1], 1)
        check(r['ops'] == r['reps']*size and r['cpu'] == meta['cpu'], key)
        check(r['enabled_ns'] == r['running_ns'] and min(r[k] for k in
              ('cycles','tsc','ops','ns','running_ns','instructions')) > 0, key)
        grouped[key].append(r)
    for job, variants in shapes.items():
        for v in variants:
            rows = grouped[*job, v]
            check([r['trial'] for r in rows] == list(range(13)), (job, v))
            check(len({r['reps'] for r in rows}) == 1, (job, v))
        for i in range(13):
            check(sorted(grouped[*job, v][i]['order'] for v in variants)
                  == list(range(len(variants))), job)
    return grouped


def aggregate(grouped):
    metrics = {}
    for key, rows in grouped.items():
        record = {}
        for measure in ('ns', 'cycles', 'tsc', 'instructions'):
            values = sorted(Fraction(r[measure], r['ops']) for r in rows)
            for idx, part in ((3, 'q1'), (6, 'median'), (9, 'q3')):
                record[measure+'_'+part] = values[idx]
        record['ns_iqr'] = record['ns_q3'] - record['ns_q1']
        record['million_per_s'] = 1000/record['ns_median']
        record['cpu_time_fraction'] = median(Fraction(r['running_ns'],r['ns']) for r in rows)
        metrics[key] = record
    results, ratios = [], []
    for job, variants in expected().items():
        a, w = job
        for v in variants:
            row = metrics[*job, v]
            result = dict(case=a, workload=w, variant=v)
            for key, val in row.items():
                result[key] = f"{float(val):.8f}"
                result[key+"_exact"] = str(val)
            results.append(result)
        slow, fast = metrics[*job, variants[0]], metrics[*job, variants[-1]]
        base = metrics[*job, variants[-2]]
        ratio = base["ns_median"]/fast["ns_median"]
        scalar = slow["ns_median"]/fast["ns_median"]
        ratios.append(dict(case=a, workload=w, baseline=variants[-2], target=variants[-1],
                           speedup_exact=str(ratio), speedup=f"{float(ratio):.8f}",
                           vs_scalar_exact=str(scalar), vs_scalar=f"{float(scalar):.8f}",
                           overlap=int(max(base["ns_q1"], fast["ns_q1"]) <=
                                       min(base["ns_q3"], fast["ns_q3"])),
                           faster=int(ratio > 1)))
    write_csv("metrics.csv", results)
    write_csv("ratios.csv", ratios)
    return metrics, ratios


def compare_table(ratios):
    lines = ["| Case | Workload | Comparator | Exact ratio | Speedup | vs scalar | IQR overlap |",
             "|---|---|---|---:|---:|---:|---|"]
    for r in ratios:
        value = f"{float(r['speedup']):.4f}×"
        if not r['faster']:
            value = f"**{value}**"
        lines.append(f"| {NAMES[r['case']]} | {LABELS[r['workload']]} | {r['baseline']} | "
                     f"{r['speedup_exact']} | {value} | {float(r['vs_scalar']):.4f}× | "
                     f"{'yes' if r['overlap'] else 'no'} |")
    return "\n".join(lines)


def timing_table(metrics, subset):
    lines = ["| Case | Workload | Path | ns/op | Q1 to Q3 | IQR | M op/s | cycles/op | inst/op |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for (a, w), variants in expected().items():
        if w not in subset:
            continue
        for v in variants:
            record = metrics[a, w, v]
            ns, lo, hi, width, rate, cycles, insns = (float(record[k]) for k in
                ('ns_median','ns_q1','ns_q3','ns_iqr','million_per_s',
                 'cycles_median','instructions_median'))
            lines.append(f"| {NAMES[a]} | {LABELS[w]} | {v} | {ns:.3f} | {lo:.3f} to {hi:.3f} | "
                         f"{width:.3f} | {rate:.4f} | {cycles:.2f} | {insns:.2f} |")
    return "\n".join(lines)


def loop_table():
    loops = read_csv("loops.csv")
    static = {r["symbol"]: int(r["instructions"]) for r in read_csv("assembly.csv")}
    lines = ["| Symbol | Loads | Stores | Fixed | Full body | Partial body | Instructions per 16 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    check(len(loops) == 14, "incomplete register audit")
    for row in loops:
        name = row["symbol"]
        check(static[name] == int(row["static"]) and row["loop_state_memory"] == "0", name)
        lines.append("| `" + name + "` | " + " | ".join(row[k] for k in
                     ("loads", "stores", "fixed", "external_body", "internal_body",
                      "dynamic_per_16")) + " |")
    return "\n".join(lines)


def assembly_table():
    rows = read_csv("assembly.csv")
    check(len(rows) == len({r['symbol'] for r in rows}) == 60, "assembly row count")
    header = ["| Symbol | Instructions | Vector stack | Calls | Jcc | JMP | Gather | Scatter |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    return "\n".join(header + ["| `" + r["symbol"] + "` | " +
        " | ".join(r[k] for k in ("instructions","vector_stack","calls","jcc","jmp","gather","scatter"))
        + " |" for r in rows])


def notes(part):
    return (ROOT/(part+"_notes.md")).read_text().strip()


def report(meta, metrics, ratios):
    parity = read_csv('parity.csv')
    receipt = ROOT/'R4.txt'
    check([r['mode'] for r in parity] == ['-I -B', '-I -O -B', '-I -B -W error'], "R4 flags")
    check(all(r['stdout_sha256'] == digest(receipt) and int(r['bytes']) == receipt.stat().st_size
              for r in parity), "R4 parity")
    check(receipt.read_text().endswith("Exact checks PASS\n"), "R4")
    cpu = meta['cpu']
    date = meta['start_utc'][:10]
    peers = meta['siblings']
    busy = ', '.join(f"CPU {i} at {100*meta['benchmark_busy'][str(i)]:.1f}%" for i in [cpu]+peers)
    kinds = {'single','batch4096','layer4096','layer65536'}
    other = set(LABELS) - kinds
    p = [r for r in ratios if r['workload'] in kinds]
    b = [r for r in p if r['workload'] == 'batch4096']
    q = [r for r in ratios if r['workload'] == 'polyvec']
    rounds = [r for r in ratios if r['workload'] == 'pipeline']
    losses = [r for r in ratios if not r['faster'] and r['baseline']=='eager']
    names = defaultdict(list)
    for r in losses:
        names[NAMES[r['case']]].append(LABELS[r['workload']])
    loss_lines = "\n".join(f"* **{name}** lost on {', '.join(jobs)}." for name, jobs in names.items())
    def wins(rows):
        return sum(r["faster"] for r in rows)
    def span(rows):
        x = [float(r['speedup']) for r in rows]
        return f"{min(x):.3f}× to {max(x):.3f}×"
    def scores(rows):
        return ', '.join(f"{NAMES[r['case']]} {float(r['speedup']):.3f}×" for r in rows)
    quick = []
    for r in b:
        a = r['case']
        def row(w, v):
            return metrics[a, w, v]
        def speeds(w):
            return ' / '.join(f"{float(row(w, v)['million_per_s']):.3f}" for v in ('eager', 'delayed'))
        icount = [float(row('batch4096', v)['instructions_median']) for v in ('eager','delayed')]
        quick.append(f"| {NAMES[a]} | {speeds('batch4096')} | {speeds('layer4096')} | "
                     f"{speeds('layer65536')} | {icount[0]:.1f} / {icount[1]:.1f} |")
    overlap = sum(r['overlap'] for r in p)
    raw = read_csv("raw.csv")
    nsamples = len(raw)
    preempted = sum(100*int(r["running_ns"]) < 98*int(r["ns"]) for r in raw)
    groups = []
    for tag, cases in [("BabyBear", ("bb16", "bb24", "bb24_p3")),
                       ("KoalaBear", ("kb16", "kb24")), ("Mersenne31", ("m31_16", "m31_24"))]:
        subset = [r for r in p if r["case"] in cases]
        groups.append(f"{tag} {wins(subset)}/{len(subset)}")
    per_field = ", ".join(groups)
    time_share = [float(m['cpu_time_fraction']) for m in metrics.values()]
    single = sum(metrics[a, w, 'scalar']['ns_median'] <=
                 min(metrics[a, w, v]['ns_median'] for v in ('eager','delayed'))
                 for a, w in expected() if w == 'single')
    lead = f"""# Poseidon2 and post-quantum AVX-512 kernels

Measured {date} on one logical CPU of the {meta['processor']}. This study covers Poseidon2, one binary Merkle layer, complete NTT-domain matrix products followed by inverse transforms, and ML-DSA rounding. 

## Findings

* **PolyVec** was faster with delayed reduction in {wins(q)} of 4 comparisons with eager SIMD. Median speedups were {scores(q)}. Each operation includes all output polynomials and inverse transforms.
* **Poseidon2** benefited from delayed reduction in {wins(p)} of 28 comparisons. The split was {per_field}. The interquartile intervals overlapped in {overlap} comparisons. For batches of 4,096 permutations the range was {span(b)}. Scalar had the lowest single-message median in {single} of 7 profiles. A vector call with one useful message pays for 16 lanes.
* **Rounding** achieved combined pipeline speedups of {scores(rounds)}. Standalone MakeHint has a different cost because the pipeline already needs the low part. The assembly audit found no conditional jumps or data-dependent addressing in the 14 SIMD rounding bodies.
* **Register use** stayed within the available ZMM registers at both widths. No SIMD permutation uses the stack or calls another function. The end-to-end wrappers have separate packing buffers. The wider linear layers pay for lane splitting, recombination and folding even when no state spills occur.
* **Compatibility** requires the 21-round BabyBear width-24 profile for the pinned upstream default. The requested 20-round profile is included as a separate experiment. Both full linear layers are invertible. Only the four-word block passes the full MDS test.

The next table lists eager / delayed medians. Parent throughput includes input gathering, the permutation, truncation to eight words and output placement. The last column counts retired instructions per permutation in the batch.

| Case | M perms/s | M parents/s, 4,096 leaves | M parents/s, 65,536 leaves | Batch instructions/perm |
|---|---:|---:|---:|---:|
{chr(10).join(quick)}

## Law-4 accounting

**N0** covers the published algorithms, parameter sets, Montgomery and Mersenne reduction, and prior delayed accumulation. **N1** covers the fixed register allocation, the chosen correction boundaries, VNNI and IFMA52 schedules, integer certificates and local timings. **N2** is unclaimed. No upstream prover, Rust implementation or complete KEM or signature operation was timed. These measurements do not establish market-wide bottlenecks, security of a custom parameter set, or FIPS validation.

The delayed or fused path failed to beat the eager wall median on **{len(losses)} of 36** comparisons. The list includes all losses even if their interquartile ranges overlap.

{loss_lines or 'No measured losses.'}

The 4×4 step replaces 13 eager field corrections with four output folds per block. Carrying two groups of eight signed 64-bit lanes through that step increases the number of machine operations. The seventh-power chain offers more opportunities to skip corrections than the cubic chain. In the matrix products, each additional column saves a reduction per output coefficient while the inverse transform retains its twiddle products. The measured counts and intervals below bound what can be inferred from those differences. Close results on this shared machine warrant a deployment-specific rerun.

## Verification receipt

| Check | Result |
|---|---|
| Python {meta['python']} | Three isolated runs, byte-identical stdout, SHA-256 `{digest(receipt)}` |
| Poseidon2 | 10,016 random states per profile, 70,112 total, plus 448 boundary or known-answer states. Scalar C, eager and delayed SIMD matched Python on every output word |
| Layouts | Seven single calls and 128 parent hashes per profile against Python, plus complete native layer comparisons before timing |
| Matrices | All 69 minors of the four-word block in every field. Direct and factored determinants agree for every width |
| PolyVec | 160 complete matrix-vector inputs and 840 output polynomials per variant checked by Python |
| ML-DSA | Two full residue sweeps, both hint bits, nine offsets per residue, and an exact interval partition for both MakeHint arguments |
| Native | 60 symbols audited in `libposeidon2_pqc.so`, SHA-256 `{meta['sha256']['libposeidon2_pqc.so']}` |

`R4.txt` contains the full deterministic transcript, including the PolyVec stage bounds and all field determinants. Random tests use fixed seeds 520000 through 520006 and 520203204. The Python oracle computes ordinary modular powers and direct integer matrix products. It does not use a Montgomery or packed SIMD representation.

{notes('params')}

{notes('pose')}

{notes('poly')}

{notes('round')}

{notes('bench')}

### Host and units

The driver ran on logical CPU {cpu}. Its SMT sibling is CPU {peers[0]}. The one-second selection sample recorded {100*meta['pre_busy'][str(cpu)]:.1f}% activity on the selected thread. During the entire run the host reported {busy}. These are aggregate busy fractions across all tasks on each thread. The median per-sample ratio of PMU running time to elapsed wall time across workloads ranged from {min(time_share):.3f} to {max(time_share):.3f}. The counters bracket the wall clock interval and can include a small extra cost. In {preempted} of {nsamples:,} samples, PMU running time fell below 98% of wall time. All samples are included. Scheduling and turbo frequency can change the ratios. No verification ran alongside this timing pass.

The build used {meta['gcc']} with `-O3 -std=c11 -march=native -Wall -Wextra -Werror -Wpedantic -fPIC`. The CPU exposes AVX-512F, DQ, BW, VL, VNNI, IFMA and VBMI2. GPU visibility was empty. The driver SHA-256 is `{meta['sha256']['poseidon2_pqc_bench']}`. `benchmarks/host.json` records the toolchain, CPU, microcode, affinity and hashes. All {nsamples:,} trial rows are in `benchmarks/raw.csv`.

For the 13 normalized measurements, Q1, median and Q3 use zero-based ranks 3, 6 and 9. IQR is Q3 minus Q1. Throughput in millions per second is 1,000 divided by median ns/op. CPU cycles and retired instructions are independent medians. The speedup is the comparator wall median divided by the last path's median. Fractions use the exact unrounded sample ratios. Their precision does not imply timing certainty. `benchmarks/metrics.csv` includes rational values for all summaries and TSC ticks, and `benchmarks/ratios.csv` gives both exact ratios.

### Wall speedups

Bold entries are losses. The target is delayed for permutations, products and MakeHint, fast for the combined pipeline and AVX-512 for the shared standalone routines.

{compare_table(ratios)}

### Full Poseidon2 results

One operation means one useful permutation for single and batch, or one parent hash for a layer. The 4k and 64k labels mean 4,096 and 65,536 child digests. The compression convention is local and uses no domain tag. Protocols requiring other padding or domain separation need their own binding.

{timing_table(metrics, kinds)}

### Full PQC results

One operation means one complete PolyVec output or one 256-coefficient polynomial for the rounding functions.

{timing_table(metrics, other)}

### Register and loop audit

`loop_counts.py` checks the exact input and output register sequence, loop trip counts, branch destinations and memory operands. The only memory reads inside the three permutation loops are broadcasts from the constant tables. Each coordinate is loaded once and written once per 16 messages. The fixed cost includes setup, the initial matrix, any field conversions and the return. For each kernel, multiplying the full body by eight and the partial body by the profile's partial count, then adding the fixed cost, gives the instruction count per batch of 16. The separate hardware instruction measurements include wrapper overhead.

{loop_table()}

### Static assembly counts

The columns count instruction sites, including loops once. Jcc counts conditional jumps. The detailed CSV includes indexed and masked memory sites. In the permutation bodies the three jumps repeat the public initial, internal and final rounds. The layer wrapper gathers and scatters at public offsets. Its vector stack count includes the packing buffer.

{assembly_table()}

## Reproduction

Run `./build_and_bench.sh` on compatible Linux hardware with user-mode PMU access. The script rebuilds the C objects, compares the three verification modes, audits the linked library, records a new timing pass, renders this report and updates the manifest. See `STAGING.md` for individual checks and artifact boundaries.
"""
    check("—" not in lead and "/home/" not in lead and "/tmp/" not in lead, "report hygiene")
    REPORT.write_text(lead)


def main():
    meta = json.loads((OUT/'host.json').read_text())
    for path, sha in meta["sha256"].items():
        if path == "benchmarks/raw.csv" or (ROOT/path).exists():
            check(digest(ROOT/path) == sha, path)
    metrics, ratios = aggregate(group_samples(meta))
    report(meta, metrics, ratios)
    print(f"{REPORT.name}  {len(metrics)} paths  {len(ratios)} comparisons")


if __name__ == '__main__':
    main()
