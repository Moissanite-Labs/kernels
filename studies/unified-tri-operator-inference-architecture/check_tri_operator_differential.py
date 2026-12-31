"""Differential driver for the frozen references and the standalone oracle.

The oracle never invokes the targets. This driver loads each namespace
separately, compares public results and inspects caller-owned buffers.
"""

from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
from random import Random
from runpy import run_path
from types import SimpleNamespace


def module(path):
    return SimpleNamespace(**run_path(str(Path(__file__).resolve().parent / path)))


oracle = module("verify_tri_operator_independent.py")
theory = module("tri_operator_theory.py")
engine = module("tri_operator_inference.py")
tasks = module("frsi_long_seq_operator.py")
graph = module("refs/graph_det_layer.py")


def equal(actual, expected, label):
    if actual != expected:
        raise ArithmeticError(f"{label}: got {str(actual)[:100]}, expected {str(expected)[:100]}")


def reject(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise ArithmeticError(f"invalid input accepted by {function.__name__}")


def theory_tests():
    for b in range(1, 17):
        hits, share = oracle.first_ties(b)
        for tick, first in enumerate(hits, 1):
            equal(theory.wall(b, tick), (first, share), "strict retrieval")
        for n, bit in product(range(32 * 2**b - 16, 32 * 2**b - 11), (0, 1)):
            equal(theory.pool(n, b, bit), oracle.pool_code(n, b, bit), "pool boundary")
        for depth in range(2 * b + 1):
            equal(theory.round_trip(b, depth), oracle.damage(b, depth)[0], "uncompute")
            equal(theory.catalytic_null(b, depth), oracle.rounded_read(b, depth), "lost deposit")
    for m, a, radix, k in product(range(5), range(4), (2, 3, 17, 65521), range(5)):
        count = 2**m * 2**a * radix**k
        equal(theory.fiber_bits(m, a, radix, k), (count - 1).bit_length(), "capacity")
    print("theory widths 1..16, 128 strict ties, 400 capacity cases")


def read_tests():
    for n in (*range(1, 65537), 2**32 - 2):
        length, width, blocks = oracle.layout(n)
        equal(engine.geometry(n), (length, width, blocks), "layout")
        for explicit in (False, True):
            fields = engine.budget(n, explicit)
            extra = blocks * 2 * blocks.bit_length() if explicit else 0
            equal((fields["labels"], fields["tape"]), (16 * blocks,) * 2, "data")
            equal((fields["parity"], fields["overflow"]), (blocks, blocks), "checks")
            equal(fields["indices"], 16 * (length + 1), "indices")
            equal(fields["field_and_control"], 272, "registers")
            equal(sum(fields.values()), width + 1 + 34 * blocks + 16 * length + 288 + extra,
                  "packed fields")

    for word in range(65536):
        tape = [word]
        symbol = (word * 17 + 8) % oracle.MOD
        equal(engine.borrow([symbol], oracle.bits_of_parity([symbol]), tape), symbol, "word")
        equal(tape, [word], "single-word restore")
    path = dag = 0
    for text, labels, answers in oracle.chains():
        checks = oracle.bits_of_parity(labels)
        equal(engine.summarize(map(int, text), len(text)), (labels, checks), "prefix")
        for tape in oracle.tapes(len(labels), len(text)):
            original = tape.copy()
            for target, expected in enumerate(answers):
                equal(engine.borrow(labels, checks, tape, target=target), expected, "boundary")
                equal(tape, original, "boundary tape")
                path += 1
    for rows, data in oracle.graphs():
        checks = oracle.bits_of_parity(data)
        for tape in oracle.tapes(len(rows), sum(data)):
            original = tape.copy()
            for j in range(len(rows)):
                expected = oracle.reverse_paths(rows, data, j)
                equal(engine.borrow(data, checks, tape, rows, j), expected, "fan-in two")
                equal(tape, original, "DAG tape")
                dag += 1
    for code, tape, expected in oracle.circuit_samples():
        original = tape.copy()
        equal(engine.arithmetic_dag(code, len(code) - 1, tape), expected, "circuit")
        equal(tape, original, "circuit tape")
    print("layout through 65536 and maximum T, single words 65536, boundaries", path,
          "DAG targets", dag, "nonlinear circuits 100")


def fault_tests():
    values = [i * 1037 for i in range(63)]
    dirty = [65535 - i for i in range(63)]
    saved = dirty.copy()
    for index, pos in product(range(63), range(17)):
        bad = values.copy()
        checks = oracle.bits_of_parity(values)
        if pos == 16:
            checks[index] ^= 1
        else:
            bad[index] ^= 2**pos
        reject(engine.borrow, bad, checks, dirty)
        equal(dirty, saved, "rejected mutation")
    reject(engine.borrow, values, oracle.bits_of_parity(values), values)
    reject(engine.borrow, [0], [0], [0], [(0,)])
    # Two bits can change a canonical zero label to three undetected.
    equal(engine.borrow([3], [0], [65535]), 3, "even parity null")
    for known, samples in oracle.lane_cases():
        equal(graph.decode(samples), known, "cycle label")
    equal(graph.decode((0, 0, 2, 6, 0)), 2, "two-lane substitution")
    print("single flips rejected 1071, two-bit null accepted, lane recoveries 405")


def graph_tests():
    # Build components afresh after each prefix. Conflicts are inconsistent
    # assignments to an already visited vertex, independently of union order.
    rng = Random(617)
    n = 6
    for trial in range(72):
        live = graph.Graph(n, 2)
        shards = [graph.Graph(n, 1) for _ in range(3)]
        adj = [[] for _ in range(n)]
        for stamp in range(1, 19):
            a, b, value = rng.randrange(n), rng.randrange(n), rng.randrange(4)
            adj[a].append((b, value))
            adj[b].append((a, -value))
            live.link(a, b, value, stamp=stamp)
            shards[rng.randrange(3)].link(a, b, value, stamp=stamp)
            restored = graph.Graph.replay(n, 2, live.checkpoint())
            equal(graph.fold(n, *(s.certificate() for s in shards)), live.certificate(),
                  "shard certificate")
            for start in range(n):
                conflict = False
                potential = {start: 0}
                todo = [start]
                while todo:
                    u = todo.pop()
                    for v, label in adj[u]:
                        guess = (potential[u] + label) % oracle.MOD
                        if v not in potential:
                            potential[v] = guess
                            todo.append(v)
                        elif guess != potential[v]:
                            conflict = True
                for end in range(n):
                    answer = "conflict" if conflict and end in potential else potential.get(end)
                    equal(live.diff(start, end), answer, "BFS")
                    equal(restored.diff(start, end), answer, "replay")
                equal(restored.witness(start), live.witness(start), "earliest conflict")
    # Match the final endpoint but swap the first hop of each trace.
    for left, right in ((1, 2), (2, 1)):
        g = graph.Graph(5, 2)
        for u, rel, v in ((0, 0, left), (4, 0, right), (1, 1, 3), (2, 1, 3)):
            g.put(u, rel, v)
        for u, via, stamp in ((0, left, 1), (4, right, 2)):
            equal(g.walk(u, (0, 1), trace=True), (3, ((via, stamp), (3, via + 2))), "trace")
        equal(g.drop(0, 0, right), False, "failed guard")
        equal(g.drop(0, 0, left), True, "live guard")
        replay = graph.Graph.replay(5, 2, g.checkpoint())
        equal((replay.clock, replay.walk(0, (0, 1), trace=True)), (6, (None, ())), "drop")
    print("graph prefixes 1296, replay and three shards, guarded drop and two-hop traces")


def channel_tests():
    for d, c, a, b in oracle.channel_cases():
        y = oracle.sensors(d, c, a, b)
        equal(engine.observe(d, c, a, b), y, "transmit")
        equal(engine.recover(y), d, "below threshold")
    r = F(1, 6)
    for d in (0, 199, 65519):
        y = oracle.sensors(d, 0, -r, r)
        equal(engine.observe(d + 1, F(-4, 3), r, -r), y, "collision")
        reject(engine.recover, y)
        for delta in (F(1, 2**120), F(1, 30)):
            equal(engine.recover(oracle.sensors(d, 0, -r - delta, r + delta)), d + 1, "above")
            equal(engine.recover(oracle.sensors(d + 1, 0, r + delta, -r - delta)), d, "below")
    # A diagnostic pass evaluates its side even when reporting a closed output.
    reject(engine.inference, [1], 1, [0], (1, 2, 3, 4), 0, (-r, r))

    def forbidden():
        raise ArithmeticError("closed branch evaluated side")

    for alias in (False, True):
        bank = list(engine.semantic((1, 3, -4, 2)))
        saved = bank.copy()
        payload = bank if alias else bank.copy()
        payload[0] += 1
        closed = engine.latch(bank, F(0), forbidden)
        equal(closed is bank, True, "bypass identity")
        delta = sum((x - i)**2 - (y - i)**2 for i, (x, y) in enumerate(zip(closed, saved)))
        equal(delta, oracle.shock(alias), "alias shock")
    for text, labels, answers in oracle.chains():
        tape = [65535] * len(labels)
        d, frozen, active = engine.inference(map(int, text), len(text), tape, (3, 5, -3, 7),
                                             F(-10**57, 29), (F(1, 7), F(-1, 7)))
        equal(tape, [65535] * len(labels), "diagnostic tape")
        equal((d, frozen), (answers[-1], (2, 2, 1, 1)), "diagnostic recovery")
        equal(active, (2 + d, 2 - d, 1 + 2*d, 1 - 2*d), "open orthogonal signal")
    print("observer 692 interior, 3 ties rejected, 12 above substitutions, latch shock 0/3")


def wire_tests():
    fixed = (10, 19, 65535, 256) * 16
    control = oracle.frame_oracle(fixed, 32)
    for row, cols in oracle.word_cases():
        wire, escapes, lossy = oracle.frame_oracle(row, cols)
        actual, count = engine.pack(row, cols)
        equal((actual, count), (wire, escapes), "frame bytes")
        equal(engine.unpack(wire), row, "reconstruction")
        equal(engine.unpack(wire, True), lossy, "base")
        reject(engine.unpack, wire[:-1])
        reject(engine.unpack, wire + bytes(1))
        joined = engine.link((fixed, row, fixed), 32)
        equal((joined[0], joined[2]), (control[0], control[0]), "isolated neighbors")
        equal(engine.unpack(joined[0], True), control[2], "local quantization")
    # Intact frame round-trip alone gives no guarantee for a changed payload.
    damaged = bytearray(oracle.frame_oracle((0,) * 64, 32)[0])
    damaged[57] ^= 128
    equal(engine.unpack(damaged)[0], 8, "unchecked low byte")
    print("12 byte-exact frames, truncation and suffix rejection, altered payload 0 -> 8")


def attention_tests():
    cases = 0
    for n in range(1, 10):
        for tile, h in product(range(1, n + 3), (0, 1, 5)):
            expected_reads = oracle.partition_cost(2**n - 1, tile, h)
            for width in (1, 7, 64):
                costs = tasks.counts(n, width, tile, h)
                pairs = sum(range(h + 1, h + n + 1))
                equal(costs["pairs"], pairs, "pair count")
                equal(costs["kv_reads"], expected_reads, "all set partitions")
                equal(costs["io_words"], 2 * width * (n + expected_reads), "logical traffic")
                core = sum((h + i) * (2 * width - 1) + (2 * (h + i) - 1) * width
                           for i in range(1, n + 1))
                equal(costs["core_flops"], core, "direct arithmetic")
                equal(costs["atomic_io_floor"] <= costs["io_words"] <= costs["naive_io_words"],
                      True, "atomic floor")
                cases += 1
    for n in (2048, 4096, 8192, 16384):
        costs = tasks.counts(n, 64, 128)
        equal(costs["io_words"], 128 * (n + sum(range(128, n + 1, 128))), "full forward")
        equal(costs["sram_slots"], 16642, "direct slots")
    equal(costs["atomic_io_floor"], 35264960, "atomic rows")
    rng = Random(8047)

    def rows(n, d):
        return tuple(tuple(rng.randint(-3, 3) for _ in range(d)) for _ in range(n))

    splits = 0
    for n, width in ((2, 1), (7, 2), (11, 3), (17, 5)):
        query, keys, values = (rows(n, width) for _ in range(3))
        keys = keys[:n // 2] + keys[:n - n // 2]
        expected = tuple(oracle.attention(query[j], keys[:j + 1], values[:j + 1])
                         for j in range(n))
        groups = sum(len(set(keys[:end])) for end in range(1, n + 1))
        equal(tasks.grouped(query, keys, values), (expected, groups), "group equivalence")
        for split, tile in product(range(1, n), (1, 2, 5, n + 1)):
            first, state = tasks.mix(query[:split], keys[:split], values[:split], None, 0, 0, tile)
            last, final = tasks.mix(query[split:], keys[split:], values[split:], state, split, 0, tile)
            equal((first, last), (expected[:split], expected[split:]), "split equivalence")
            equal(final, (keys, values), "continued history")
            equal(state, (keys[:split], values[:split]), "stable earlier snapshot")
            splits += 1

    past = 16384
    keys = rows(past + 1, 2)
    vals = tuple((F(j, 13), F(1 - j, 61)) for j in range(past + 1))
    out, _ = tasks.mix(((1, -2),), keys[-1:], vals[-1:], (keys[:-1], vals[:-1]), past, 0, 3)
    equal(out[0], oracle.attention((1, -2), keys, vals), "rational 16K continuation")
    equal(tasks.streaming_bits(past, 64, 8), 8388608, "exact history")
    # Negative control for lifetime of tensors retained by reference.
    ks, vs = [[1]], [[2]]
    _, shadow = tasks.mix(((1,),), ks, vs, None, 0, 0, 1)

    def continuation():
        return tasks.mix(((1,),), ((1,),), ((0,),), shadow, 1, 0, 1)[0][0][0]

    clean = continuation()
    ks[0][0], vs[0][0] = 2, 20
    mutated = continuation()
    equal(clean, 1, "stable continuation")
    equal(mutated, F(40, 3), "mutable row counterexample")
    print("cost cases", cases, "split runs", splits, "16K continuation",
          "mutable row effect", clean, "->", mutated)


def dispatch_tests():
    unit = 65536
    cap = 2**31
    cases = 0
    for p, r in product((512, 2048, 4096), (16, 32)):
        for g in range(r):
            current = (p + g - 1) * unit if g else 0
            row = (0, p, g, r, 0 if g else -1, current, 0)
            for q in range(1, r - g + 1):
                need = oracle.required_bytes(p, g, r, q, current, unit)
                equal(tasks.reservation(row, q, unit), need, "reservation")
                moved = current
                work = comb(p + g + q, 2) - (comb(p + g, 2) if g else 0)
                equal(tasks.audit([row], (True, False), need, unit, [(1, [0], q)]),
                      (need, moved, (0, work)), "debit, move, work")
                cases += 1
    # Independent checks across both workers. Never spend a same-wave release.
    rng = Random(59)
    snapshots = 0
    workload = list(product((512, 2048, 4096), (16, 32))) * 4
    for _ in range(200):
        ready = []
        for i, (p, r) in enumerate(rng.sample(workload, 10)):
            g = rng.randrange(r) if i else r - 1
            size = (p + g - 1) * unit if g else 0
            ready.append((i, p, g, r, rng.randrange(2) if g else -1, size, i))
        available = cap - sum(item[5] for item in ready)
        equal(available >= unit, True, "valid synthetic starting reservation")
        for free in (0, unit, available):
            for busy in product((False, True), repeat=2):
                actions = tasks.plan(10, ready, busy, free, unit)
                used = set()
                workers = set()
                required = transferred = 0
                work = [0, 0]
                equal(bool(actions), not all(busy), "finishing action available")
                for worker, ids, q in actions:
                    equal(worker in workers or busy[worker], False, "duplicate or busy worker")
                    workers.add(worker)
                    equal(1 <= len(ids) <= 8 and type(q) is int and q > 0, True, "action")
                    batch = set()
                    for i in ids:
                        equal(i in used, False, "duplicate request")
                        used.add(i)
                        _, p, g, r, owner, current, _ = ready[i]
                        batch.add((g > 0, p + g))
                        equal(g + q <= r, True, "quantum")
                        required += oracle.required_bytes(p, g, r, q, current, unit)
                        if g and worker != owner:
                            transferred += current
                        work[worker] += comb(p + g + q, 2) - (comb(p + g, 2) if g else 0)
                    equal(len(batch), 1, "homogeneous batch")
                equal(required <= free, True, "joint reservation")
                equal(tasks.audit(ready, busy, free, unit, actions),
                      (required, transferred, tuple(work)), "dispatch audit")
                snapshots += 1
    equal(tasks.schedule_witness(), (43096688, 1081606144), "offline cohort")
    print("quantum budgets", cases, "dispatch snapshots", snapshots, "offline balance verified")


if __name__ == "__main__":
    theory_tests()
    read_tests()
    fault_tests()
    graph_tests()
    channel_tests()
    wire_tests()
    attention_tests()
    dispatch_tests()
    print("PASS DIFFERENTIAL SYMBOLIC_ALGORITHMIC_REFERENCE NO_PROMOTION")
