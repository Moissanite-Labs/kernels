#!/usr/bin/env python3
"""Fit copy engine timings and check held-out predictions.

  copy_engine_calibrator.py emit probes.csv              write the probe suite
  copy_engine_calibrator.py program ID                   print the transfer order of one probe
  copy_engine_calibrator.py judge measured.csv           fit on the fit split, score the held-out split, print PASS or KILL (exit 1)
  copy_engine_calibrator.py selftest                     run the gate on synthetic engines, good and bad

The input CSV has columns id and time in a single time unit. See the study README for the method.
"""
import argparse, csv, os, sys
from fractions import Fraction as Fr
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from suite_common import FREE, LCG, Checks, SpecError, need, refuses
from dial_compiler import READ, WRITE, Machine, grouped_order, run_fenced, run_in_order

ERR_GATE, FLIP_GATE = Fr(5, 100), Fr(3, 100)


# ---------------------------------------------------------------------- probes
def lag_order(n, k):
    """Reads lead writes by k tiles: R0..R(k-1), then W0 Rk W1 R(k+1) ...  k=1 is the simple order."""
    out = [(i, READ) for i in range(min(k, n))]
    for i in range(n):
        out.append((i, WRITE))
        if i + k < n:
            out.append((i + k, READ))
    return tuple(out)


def probe_order(p):
    return grouped_order(p["tiles"], p["param"]) if p["order"] == "batch" else lag_order(p["tiles"], p["param"])


def probes():
    """Use different tile counts for fitting and scoring."""
    out = []
    for split, Ns, Bs in (("fit", (1, 16, 64), (1, 2, 4, 16)), ("holdout", (24, 40, 56, 80, 96, 120), (2, 3, 5, 6, 8, 12))):
        for n in Ns:
            for B in Bs:
                kinds = [("batch", U) for U in sorted({1, max(1, B // 2), B})] + [("lag", k) for k in sorted({max(1, B // 2), B - 1, B} - {0, 1})]
                for order, param in kinds:
                    if param <= n:
                        out.append({"id": len(out), "split": split, "tiles": n, "buffers": B, "order": order, "param": param})
    return out


def write_probes(path):
    rows = probes()
    with open(path, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------------- fit and judge
def candidates():
    for a in (*range(1, 13), 16, 20, 21, 24, 32):
        for b in range(1, 7):
            for P in (1, 2, 4):
                yield (a, b, P, P, FREE)
                yield (a, b, FREE, FREE, P)


def predict(theta, p, _cache={}):
    key = theta, p["id"]
    if key not in _cache:
        _cache[key] = run_in_order(Machine(p["tiles"], p["buffers"], *theta), probe_order(p))[0]
    return _cache[key]


def line_fit(x, y):
    """Fit y = tau*x + c with exact weights 1/y^2 and a nonnegative intercept."""
    w = [1 / (v * v) for v in y]
    S, X, Y = sum(w), sum(a * u for a, u in zip(w, x)), sum(a * v for a, v in zip(w, y))
    XX, XY = sum(a * u * u for a, u in zip(w, x)), sum(a * u * v for a, u, v in zip(w, x, y))
    d = S * XX - X * X
    if d:
        tau, c = (S * XY - X * Y) / d, (XX * Y - X * XY) / d
        if c >= 0:
            return tau, c
    return XY / XX, Fr(0)


def judge(measured):
    """Fit and score a mapping from probe IDs to measured times."""
    ps = probes()
    need(set(measured) == {p["id"] for p in ps}, "every probe needs exactly one time")
    t = {k: Fr(v).limit_denominator(10**6) for k, v in measured.items()}
    need(all(v > 0 for v in t.values()), "times must be positive")
    fit, hold = ([p for p in ps if p["split"] == s] for s in ("fit", "holdout"))
    y, best = [t[p["id"]] for p in fit], None
    for th in candidates():
        x = [predict(th, p) for p in fit]
        tau, c = line_fit(x, y)
        if tau <= 0:
            continue
        cost = sum(((tau * u + c - v) / v) ** 2 for u, v in zip(x, y))
        if best is None or cost < best[0]:
            best = (cost, th, tau, c)
    need(best is not None, "no candidate gives a positive time scale")
    _, th, tau, c = best
    pred = {p["id"]: tau * predict(th, p) + c for p in hold}
    err = median(abs(pred[k] - t[k]) / t[k] for k in pred)
    flips = pairs = 0
    groups = {}
    for p in hold:
        groups.setdefault((p["tiles"], p["buffers"]), []).append(p["id"])
    for ids in groups.values():
        for i in ids:
            for j in ids:
                if pred[i] < pred[j]:                        # the model says i beats j; the engine must not say otherwise by > 3%
                    pairs += 1
                    flips += t[i] > t[j] * (1 + FLIP_GATE)
    return {"pass": err <= ERR_GATE and flips == 0, "theta": th, "tau": tau, "overhead": c, "median_error": err, "flips": flips, "pairs": pairs, "holdout": len(hold)}


def describe(r):
    a, b, pr, _, ps = r["theta"]
    ports = f"{ps} shared" if ps < FREE else f"{pr}R+{pr}W"
    return (f"{'PASS' if r['pass'] else 'KILL'}  median error {100 * float(r['median_error']):.2f}%, reversals {r['flips']}/{r['pairs']}, "
            f"fit a={a} b={b} ports={ports} tick={float(r['tau']):.3f} overhead={float(r['overhead']):.2f}")


# ---------------------------------------------------------------------- synthetic engines
def run_coupled(p, a, b, slow):
    """Bandwidth-limited engine: a transfer's latency grows by `slow` cycles for each transfer already in flight. 1R+1W."""
    n, B, free, r, end, head, flight = p["tiles"], p["buffers"], [0] * p["buffers"], {}, 0, 0, []
    last = {READ: -1, WRITE: -1}
    for i, d in probe_order(p):
        t = max(head, last[d] + 1, free[i % B] if d == READ else r[i])
        done = t + (a if d == READ else b) + slow * sum(f > t for f in flight)
        flight = [f for f in flight if f > t] + [done]
        head = last[d] = t
        if d == READ:
            r[i] = done
        else:
            free[i % B] = end = max(end, done)
    return end


def synthetic_engines():
    g = LCG(21)
    M = lambda p, *th: Machine(p["tiles"], p["buffers"], *th)
    sep, pool = (6, 2, 1, 1, FREE), (8, 1, FREE, FREE, 1)

    def jitter(base, spread):                                # median of 31 runs per probe, as the protocol asks
        return lambda p: median(run_in_order(M(p, *sep), probe_order(p), [base + g(spread + 1) for _ in range(p["tiles"])])[0] for _ in range(31))

    return [("ideal 1R+1W, 1.7 ns tick, 40 ns overhead", True, lambda p: Fr(17, 10) * run_in_order(M(p, *sep), probe_order(p))[0] + 40),
            ("ideal shared port", True, lambda p: run_in_order(M(p, *pool), probe_order(p))[0]),
            ("1R+1W with 2% timer noise", True, lambda p: run_in_order(M(p, *sep), probe_order(p))[0] * Fr(980 + g(41), 1000)),
            ("mild jitter: read latency 20 + uniform{0,1}", True, jitter(20, 1)),
            # A batch waits for the slowest of its B reads, so jitter hurts batches more than interleaved orders and flips near-ties.
            # The median error alone would pass this engine; the reversal test is what catches it.
            ("strong jitter: read latency 6 + uniform{0,1,2}", False, jitter(6, 2)),
            ("full fence between dependent transfers", False, lambda p: run_fenced(M(p, *sep), probe_order(p))[0]),
            ("latency grows with load (bandwidth-coupled)", False, lambda p: run_coupled(p, 4, 2, 3))]


def selftest():
    ck = Checks("STEP 0 copy_engine_calibrator: gate logic on synthetic engines only; NO real copy engine has been measured")
    ps = probes()
    n_fit = sum(p["split"] == "fit" for p in ps)
    ck("K1 probe suite", len(ps) >= 200 and len({(p["tiles"], p["buffers"], p["order"], p["param"]) for p in ps}) == len(ps), f"{n_fit} fit + {len(ps) - n_fit} held out = {len(ps)} probes")
    ck("K2 every probe is a complete program that a plain in-order engine can run",
       all(sorted(probe_order(p)) == sorted(grouped_order(p["tiles"], 1)) and run_in_order(Machine(p["tiles"], p["buffers"], 6, 2, 1, 1), probe_order(p))[0] > 0 for p in ps))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "copy_engine_probes.csv")
    with open(path, encoding="utf8", newline="") as f:
        ck("K3 copy_engine_probes.csv is current", [{k: str(v) for k, v in p.items()} for p in ps] == list(csv.DictReader(f)))
    for k, (name, good, engine) in enumerate(synthetic_engines()):
        r = judge({p["id"]: engine(p) for p in ps})
        ck(f"K{4 + k} {name}: must {'PASS' if good else 'KILL'}", r["pass"] == good, describe(r))
    ck("K11 guards", refuses(judge, {0: 1}) and refuses(judge, {p["id"]: 0 for p in ps}))
    return ck.done()


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("emit").add_argument("file")
    sub.add_parser("program").add_argument("id", type=int)
    sub.add_parser("judge").add_argument("file")
    sub.add_parser("selftest")
    z = ap.parse_args(argv)
    if z.cmd == "selftest":
        return selftest()
    try:
        if z.cmd == "emit":
            print(write_probes(z.file), "probes")
            return 0
        if z.cmd == "program":
            ps = probes()
            need(0 <= z.id < len(ps), "no such probe")
            print(ps[z.id])
            for i, d in probe_order(ps[z.id]):
                print("RW"[d], f"tile={i} buf={i % ps[z.id]['buffers']}")
            return 0
        with open(z.file, encoding="utf8", newline="") as f:
            r = judge({int(x["id"]): Fr(x["time"]) for x in csv.DictReader(f)})
    except (SpecError, OSError, ValueError, KeyError, TypeError) as e:
        print("REJECTED:", e, file=sys.stderr)
        return 2
    print(describe(r))
    return int(not r["pass"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
