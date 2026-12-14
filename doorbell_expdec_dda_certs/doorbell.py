"""Bounded asynchronous slots against a serial, unbounded per-owner store."""

from itertools import product

IDLE, WAIT, READY = range(3)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def index(seq, loop, layer, passes, layers):
    return seq * passes * layers + loop * layers + layer


def shared(seq, loop, layer, passes, layers):
    return seq * layers + layer


class Cache:
    """A drained slot can still hold dirty data. Each new lease gets a fresh epoch."""

    def __init__(self, passes, layers, capacity, address=index):
        check(1 <= passes <= 8 and layers >= 1 and capacity >= 1, "cache geometry")
        self.passes = passes
        self.layers = layers
        self.capacity = capacity
        self.address = address
        self.backing = {}
        self.tags = [None] * capacity
        self.phase = [IDLE] * capacity
        self.values = [0] * capacity
        self.hand = self.epoch = 0

    def spill_key(self, key):
        return self.address(*key, self.passes, self.layers)

    def reserve(self, key):
        check(key[0] >= 0 and 0 <= key[1] < self.passes and 0 <= key[2] < self.layers, "owner")
        for slot, tag in enumerate(self.tags):
            if tag and tag[:3] == key:
                if self.phase[slot] != IDLE:
                    return None
                break
        else:
            for offset in range(self.capacity):
                slot = (self.hand + offset) % self.capacity
                if self.phase[slot] == IDLE:
                    break
            else:
                return None
            old = self.tags[slot]
            if old:
                self.backing[self.spill_key(old[:3])] = self.values[slot]
            self.values[slot] = self.backing.get(self.spill_key(key), 0)
            self.hand = (slot + 1) % self.capacity
        self.epoch += 1
        self.tags[slot] = (*key, self.epoch)
        self.phase[slot] = WAIT
        return slot, self.tags[slot]

    def accepts(self, ticket, step, project=None):
        slot, tag = ticket
        if step not in (WAIT, READY) or not 0 <= slot < self.capacity or not self.tags[slot]:
            return False
        current = (*self.tags[slot], self.phase[slot])
        event = (*tag, step)
        return current == event if project is None else project(current) == project(event)

    def complete(self, ticket, step):
        slot, tag = ticket
        if not self.accepts(ticket, step):
            return None
        if step == WAIT:
            self.phase[slot] = READY
            return 0
        # Consume the prefetched value and install a distinguishable new state.
        previous = self.values[slot]
        self.values[slot] = tag[3]
        self.phase[slot] = IDLE
        return previous


class Trace:
    def __init__(self, passes, layers, capacity):
        self.good = Cache(passes, layers, capacity)
        self.bad = Cache(passes, layers, capacity, shared)
        self.reference = {}
        self.errors = self.reads = self.digest = 0

    def issue(self, key):
        ticket = self.good.reserve(key)
        check(ticket is not None and ticket == self.bad.reserve(key), "issue")
        return ticket

    def publish(self, ticket):
        check(self.good.complete(ticket, WAIT) == self.bad.complete(ticket, WAIT) == 0,
              "publish")

    def drain(self, ticket):
        _, tag = ticket
        key = tag[:3]
        expected = self.reference.get(key, 0)
        observed = self.good.complete(ticket, READY)
        stale = self.bad.complete(ticket, READY)
        check(observed == expected and stale is not None, "drain")
        self.reference[key] = tag[3]
        self.reads += 1
        self.errors += stale != expected
        self.digest = (self.digest * 65599 + observed * 257 + stale) & 0xffffffff
        return observed, stale

    def serial(self, key):
        ticket = self.issue(key)
        self.publish(ticket)
        return self.drain(ticket)


def schedules(keys, phase):
    """All topological orders for ordered issues, two slots and exclusive keys."""
    if min(phase) == 3:
        yield ()
        return
    for i, step in enumerate(phase):
        if step == 3:
            continue
        if step == 0:
            if 0 in phase[:i] or sum(s in (1, 2) for s in phase) == 2:
                break
            if any(keys[j] == keys[i] and s in (1, 2) for j, s in enumerate(phase)):
                break
        phase[i] += 1
        for tail in schedules(keys, phase):
            yield ((i, step),) + tail
        phase[i] -= 1


def explore(passes, counts):
    alphabet = list(product(range(2), sorted({0, passes - 1}), range(2)))
    for word in product(alphabet, repeat=4):
        trace = Trace(passes, 2, 2)
        for i, key in enumerate(word):
            trace.serial(key)
            if i == 1:
                check(not trace.errors, "short trace")
        counts["serial"] += 1
        record(trace, counts, passes)

    first = (0, 0, 0)
    other = (0, passes - 1, 0) if passes > 1 else (1, 0, 0)
    keys = [first, (0, 0, 1), other, first]
    for schedule in schedules(keys, [0] * 4):
        trace = Trace(passes, 2, 2)
        tickets = []
        for i, step in schedule:
            if step == 0:
                tickets.append(trace.issue(keys[i]))
            elif step == 1:
                trace.publish(tickets[i])
            else:
                trace.drain(tickets[i])
        counts["interleavings"] += 1
        record(trace, counts, passes)


def record(trace, counts, passes):
    if passes == 1:
        check(not trace.errors, "single pass")
        counts["single_pass"] += 1
    counts["reads"] += trace.reads
    counts["shared_errors"] += trace.errors
    counts["digest"] = (counts["digest"] * 33 + trace.digest) & 0xffffffff


def churn(passes, counts):
    trace = Trace(passes, 4, 4)
    previous = []
    first = None
    # Cross the 16-bit epoch boundary. Delay acknowledgements across slot reuse.
    for batch in range(16385 if passes == 8 else 2049):
        key = ((batch // passes) % 2, batch % passes)
        tickets = [trace.issue((*key, layer)) for layer in range(4)]
        cache = trace.good
        if batch == 0:
            first = tickets[0]
        if batch == 16384:
            slot, (seq, loop, layer, epoch) = first
            check(tickets[0] == (slot, (seq, loop, layer, epoch + 65536)), "wrap setup")
            check(cache.complete(first, WAIT) is None, "16-bit publish replay")
        check(cache.reserve((1 - key[0], 0, 0)) is None, "busy victim")
        check(cache.complete(tickets[0], READY) is None, "early drain")
        if previous:
            check(cache.complete(previous[0], WAIT) is None, "late publish")
        for ticket in reversed(tickets):
            trace.publish(ticket)
        if batch == 16384:
            check(cache.complete(first, READY) is None, "16-bit drain replay")
        if previous:
            check(cache.complete(previous[1], READY) is None, "late drain")
        for i in range(4):
            trace.drain(tickets[(i + batch) % 4])
        check(cache.complete(tickets[0], READY) is None, "double drain")
        previous = tickets
    check(bool(trace.errors) == (passes > 1), "missing loop failure")
    counts["long_reads"] += trace.reads
    record(trace, counts, passes)


def spill_mutants():
    # Exercise each changed address calculation on a full dirty spill sweep.
    variants = {
        "shared": shared,
        "no sequence": lambda s, p, l, t, n: p*n + l,
        "no layer": lambda s, p, l, t, n: (s*t+p)*n,
        "short pitch": lambda s, p, l, t, n: (s*t+p)*(n-1) + l,
        "short sequence": lambda s, p, l, t, n: (s*(t-1)+p)*n + l,
        "or for add": lambda s, p, l, t, n: ((s*t+p)*n) | l,
        "byte offset": lambda s, p, l, t, n: index(s, p, l, t, n) & 255,
        "layer mask": lambda s, p, l, t, n: (s*t+p)*n + (l & 7),
        "pass mask": lambda s, p, l, t, n: (s*t+(p & 3))*n + l,
        "sequence mask": lambda s, p, l, t, n: ((s & 1)*t+p)*n + l,
    }
    controls = 0
    signatures = set()
    for name, address in variants.items():
        good = Cache(8, 12, 1)
        bad = Cache(8, 12, 1, address)
        signature = []
        for key in product(range(3), range(8), range(12)):
            for cache in (good, bad):
                ticket = cache.reserve(key)
                check(cache.complete(ticket, WAIT) == 0, name)
                value = cache.complete(ticket, READY)
                check(value is not None, name)
                if cache is good:
                    check(value == 0, name)
                else:
                    signature.append(value)
        controls += 1
        check(any(signature) and tuple(signature) not in signatures, name)
        signatures.add(tuple(signature))
    return controls, len(signatures)


def doorbell_mutants():
    # Mutate the equality comparator in the completion path. Each faulty gate
    # must accept a different non-empty subset of the same negative corpus.
    fields = ["sequence", "pass", "layer", "epoch", "phase"]
    masks = [("drop " + f, i, 0) for i, f in enumerate(fields)]
    masks += [("truncate " + f, i, mask)
              for i, (f, mask) in enumerate(zip(fields, [1, 3, 7, 255]))]
    masks += [("low bit " + f, i, ~1) for i, f in enumerate(fields[:4])]
    masks += [("16-bit wrap", 3, 65535)]
    current = (2, 6, 10, 65538, READY)
    probes = [current[:i] + (v,) + current[i+1:]
              for i, values in enumerate([[0, 1, 3], [2, 5, 7], [2, 9, 11],
                                          [2, 65282, 65537, 65539], [WAIT]])
              for v in values]
    controls = 0
    signatures = set()
    for name, field, mask in masks:
        def project(tag):
            return tag[:field] + (tag[field] & mask,) + tag[field+1:]

        cache = Cache(8, 12, 1)
        cache.epoch = current[3] - 1
        ticket = cache.reserve(current[:3])
        check(cache.complete(ticket, WAIT) == 0, name)
        for probe in probes:
            check(cache.complete((0, probe[:4]), probe[4]) is None, name)
        check(cache.accepts(ticket, READY, project), name)
        signature = tuple(cache.accepts((0, probe[:4]), probe[4], project) for probe in probes)
        check(cache.complete(ticket, READY) == 0, name)
        controls += 1
        check(any(signature) and signature not in signatures, name)
        signatures.add(signature)
    cache = Cache(2, 2, 2)
    key = (0, 0, 0)
    first = cache.reserve(key)
    check(cache.reserve(key) is None, "duplicate pending")
    check(cache.complete(first, WAIT) == 0 and cache.reserve(key) is None, "duplicate ready")
    slot, tag = cache.reserve((0, 1, 0))
    check(cache.complete(((slot + 1) % 2, tag), WAIT) is None, "slot off by one")
    check(cache.complete((slot, tag), WAIT) == 0, "correct slot")
    return controls + 1, len(signatures) + 1


def report():
    counts = dict(digest=0, interleavings=0, long_reads=0, reads=0, serial=0,
                  shared_errors=0, single_pass=0)
    for passes in range(1, 9):
        explore(passes, counts)
        churn(passes, counts)
    trace = Trace(2, 2, 2)
    for key in product([0], range(2), range(2)):
        trace.serial(key)
    counts["expected"], counts["observed"] = trace.serial((0, 0, 0))
    check((counts["expected"], counts["observed"]) == (1, 3), "loop zero witness")
    controls, killed = map(sum, zip(spill_mutants(), doorbell_mutants()))
    check(controls == killed == 25, "doorbell mutants")
    return dict(counts, controls=controls, killed=killed, mutants=25)
