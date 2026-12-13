"""Per-query depth mixing over four saved values. All errors are exact."""

from fractions import Fraction

SCALE = 8
PROFILES = {"early": (5, 1, 1, 1), "uniform": (2, 2, 2, 2), "shuffle": (1, 1, 1, 5)}
LAYERS, TRIALS = 64, 256
BASE_OPS = 4 * LAYERS                       # two products, two additions per layer
EXTRA_OPS = 4 + 3 + 1 + 2 + 1              # dot, complement, blend


def mix(current, bank, weights, alpha, scale):
    """Return None for a rejected input. Both alpha and weights use scale."""
    if not (1 <= len(bank) == len(weights) <= 32 and 1 <= scale <= 32767
            and 0 <= alpha <= scale and min(weights) >= 0 and sum(weights) == scale):
        return None
    radius = max(abs(current), *map(abs, bank))
    if radius > 32767:
        return None
    mean = sum(Fraction(w, scale) * v for w, v in zip(weights, bank))
    value = current + Fraction(alpha, scale) * (mean - current)
    if abs(value) > radius:
        raise ArithmeticError("depth blend exceeded its input radius")
    return value


def gate(base, trial, extra, cost):
    return base > 0 and 100 * trial <= 98 * base and 20 * extra < cost


def trials():
    state = 43

    def draw():
        nonlocal state
        state = (1664525 * state + 1013904223) % (1 << 32)
        return state >> 16

    for i in range(TRIALS):
        r = draw()
        cue = (1 - 2 * (r & 1)) * (24 + (r >> 1) % 24)
        trace = cue
        for _ in range(64 << (i % 5)):
            event = draw() % 16
            trace += (event == 0) - (event == 1)
        yield 320 * cue, trace, [draw() % 17 - 8 for _ in range(LAYERS)]


def errors():
    # Reuse the trace and the depth noise across both directions and all readouts.
    out = {"base_ops": BASE_OPS, "extra_ops": EXTRA_OPS, "trials": TRIALS}
    denom = TRIALS * SCALE**4
    out["mse_den"] = denom
    for name, gain, direction in (("decay", 320, -1), ("stale", 160, 1)):
        digest = 14695981039346656037
        sse = dict.fromkeys(("base", *PROFILES), 0)
        for target, trace, noise in trials():
            x, bank = gain * trace, []
            for layer, nuisance in enumerate(noise):
                if layer % 16 == 0:
                    bank.append(x)
                x += direction * (2 + layer % 2) * trace + (2 + layer % 3) * nuisance
            predictions = {"base": x}
            for profile, weights in PROFILES.items():
                predictions[profile] = mix(x, bank, weights, 4, SCALE)
            for profile, pred in predictions.items():
                if pred is None:
                    raise ValueError("valid depth readout rejected")
                sse[profile] += (pred - target)**2
                scaled = pred * SCALE**2
                if scaled.denominator != 1:
                    raise ArithmeticError("inexact prediction")
                digest = (digest ^ scaled.numerator) * 1099511628211 % (1 << 64)
        out[f"{name}_digest"] = digest
        for profile, error in sse.items():
            numerator = error * SCALE**4
            if numerator.denominator != 1:
                raise ArithmeticError("inexact MSE")
            out[f"{name}_{profile}"] = numerator.numerator
        out[f"{name}_pass"] = int(gate(sse["base"], sse["early"], EXTRA_OPS, BASE_OPS))
    return out


def mutations():
    seen = set()
    controls = killed = 0

    def probe(name, clean, faulty):
        nonlocal controls, killed
        if name in seen or not clean or faulty:
            raise ValueError(name)
        seen.add(name)
        controls += int(clean)
        killed += int(not faulty)

    # Exercise the last legal tap, maximum scale and both endpoints.
    edge = (0,) * 31 + (32767,)
    for alpha, expected in ((0, -32767), (32767, 32767)):
        if mix(-32767, edge, edge, alpha, 32767) != expected:
            raise ValueError("blend endpoint")

    x, bank, w, a, s = -11, (19, 2, -13, 7), PROFILES["early"], 3, SCALE
    correct = mix(x, bank, w, a, s)
    for name, taps, weights, alpha, scale in (
        ("alpha underflow", bank, w, -1, s),
        ("alpha overflow", bank, w, s + 1, s),
        ("mass short", bank, (4, 1, 1, 1), a, s),
        ("mass excess", bank, (6, 1, 1, 1), a, s),
        ("zero divisor", bank, (0, 0, 0, 0), 0, 0),
        ("oversize bank", bank + (0,) * 29, w + (0,) * 29, a, s),
        ("tap overflow", (32768, *bank[1:]), w, a, s),
    ):
        probe(name, correct is not None, mix(x, taps, weights, alpha, scale) is not None)

    # A negative coefficient can violate the radius even with unit total mass.
    taps, bad = (11, 11, -11, 11), (7, 1, -1, 1)
    if sum(v * weight for v, weight in zip(taps, bad)) <= 11 * s:
        raise ValueError("missing expansion witness")
    probe("signed mass", mix(x, taps, w, s, s) is not None, mix(x, taps, bad, s, s) is not None)

    # Corrupt the integer implementation and compare to an independent rational.
    dot = sum(v * weight for v, weight in zip(bank, w))
    keep = (s - a) * s * x
    full = keep + a * dot
    rotated = sum(v * weight for v, weight in zip(bank[1:] + bank[:1], w))
    byte_dot = sum((v % 256) * weight for v, weight in zip(bank, w))
    truncated = a // s
    results = set()
    for name, numerator in (
        ("tap rotation", keep + a * rotated),
        ("read current", full + a * (x - bank[-1])),
        ("lost tail", full - a * bank[-1]),
        ("repeat tap", full + a * (bank[-2] - bank[-1])),
        ("unsigned byte", keep + a * byte_dot),
        ("lost sign", -keep + a * dot),
        ("round mean", keep + a * (dot // s) * s),
        ("truncate alpha", (1 - truncated) * x * s * s + truncated * s * dot),
        ("omit complement", x * s * s + a * dot),
        ("swap paths", a * s * x + (s - a) * dot),
        ("divide by tap count", keep + a * dot * s // len(bank)),
        ("byte wrap", full % 256),
    ):
        if numerator in results:
            raise ValueError("duplicate arithmetic witness")
        results.add(numerator)
        probe(name, Fraction(full, s * s) == correct, Fraction(numerator, s * s) == correct)

    # Apply each changed decision rule to its boundary witness.
    for name, base, trial, extra, mutant in (
        ("binary64 tie", 10**16, 98 * 10**14 + 1, 4,
         lambda b, t, e: 100.0 * float(t) <= 98.0 * float(b) and e < 5),
        ("reject exact lift", 100, 98, 4, lambda b, t, e: 100 * t < 98 * b and e < 5),
        ("include cost cap", 100, 97, 5, lambda b, t, e: 100 * t <= 98 * b and e <= 5),
        ("truncate error ratio", 1000, 981, 4, lambda b, t, e: 100 * t // b <= 98 and e < 5),
    ):
        expected = Fraction(base - trial, base) >= Fraction(2, 100) and extra < 5
        probe(name, gate(base, trial, extra, 100) == expected, mutant(base, trial, extra) == expected)
    return {"controls": controls, "killed": killed, "mutants": len(seen)}


def report():
    return {**errors(), **mutations()}
