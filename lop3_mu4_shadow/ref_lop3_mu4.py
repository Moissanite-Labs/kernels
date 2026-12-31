"""Exact CPU references. Arithmetic uses Python int or exact Fraction."""
from fractions import Fraction
from itertools import product
from random import Random
from typing import NamedTuple

GRAY = ((0, 0), (0, 1), (1, 1), (1, 0))
U32 = (1 << 32) - 1
INT32_MAX = (1 << 31) - 1


class Quadrature(NamedTuple):
    n0: int
    n1: int
    n2: int
    n3: int
    i: int
    q: int
    total: int
    power: int
    missing: int
    unexpected: int


class Planes(NamedTuple):
    pulses: int
    a: int
    b: int
    observed: int
    expected: int


def quadrature(counts, missing=0, unexpected=0):
    """Unbounded exact summary, also usable after merging large window counts."""
    n0, n1, n2, n3 = counts
    if any(type(n) is not int or n < 0 for n in (n0, n1, n2, n3)):
        raise ValueError("counts must be nonnegative integers")
    i, q = n0 - n2, n1 - n3
    return Quadrature(n0, n1, n2, n3, i, q, n0 + n1 + n2 + n3,
                      i * i + q * q, int(bool(missing)), int(bool(unexpected)))


def quad_mask_reference(window):
    """Enumerate lanes directly. Pulses require both an observed and expected tick."""
    if any(type(word) is not int or not 0 <= word <= U32 for word in window):
        raise ValueError("five unsigned 32-bit planes required")
    pulses, a, b, observed, expected = window
    counts = [0, 0, 0, 0]
    for lane in range(32):
        if (pulses & observed & expected) >> lane & 1:
            phase = ((a >> lane) & 1, (b >> lane) & 1)
            counts[GRAY.index(phase)] += 1
    unexpected = ((observed | pulses) & ~expected) | (pulses & ~observed)
    return quadrature(counts, expected & ~observed, unexpected)


def quad_byte_reference(byte):
    """Eight observed ticks, LSB first, starting at phase zero."""
    if type(byte) is not int or not 0 <= byte <= 255:
        raise ValueError("an unsigned byte is required")
    counts = [0, 0, 0, 0]
    for tick in range(8):
        counts[tick % 4] += (byte >> tick) & 1
    return quadrature(counts)


def window_from_ticks(base_u32, ticks):
    """Encode up to 32 ordered slots: True pulse, False quiet, None missing."""
    if type(base_u32) is not int or not 0 <= base_u32 <= U32:
        raise ValueError("bad uint32 starting tick")
    ticks = tuple(ticks)
    if len(ticks) > 32:
        raise ValueError("split long streams before packing")
    pulses = a = b = observed = 0
    for lane, reading in enumerate(ticks):
        if reading is not None and type(reading) is not bool:
            raise ValueError("each tick must be True, False or None")
        bit = 1 << lane
        phase_a, phase_b = GRAY[((base_u32 + lane) & U32) % 4]
        a |= phase_a * bit
        b |= phase_b * bit
        if reading is not None:
            observed |= bit
            if reading:
                pulses |= bit
    return Planes(pulses, a, b, observed, (1 << len(ticks)) - 1)


def mask_vectors():
    """One-lane truth tables, phase collisions, drop/replay cases, and mixed planes."""
    for a, b, pulse, observed, expected in product(range(2), repeat=5):
        for lane in range(32):
            bit = 1 << lane
            yield Planes(pulse * bit, a * bit, b * bit, observed * bit, expected * bit)
    for phase_a, phase_b in GRAY:
        yield Planes(U32, phase_a * U32, phase_b * U32, U32, U32)
    base = U32 - 2
    prefix = (True, None, False, True)
    streams = (
        (), (False,), (None,), (True,) * 32, (None,) * 32,
        (True, False, False, False) * 8, (True, False, True, False) * 8,
        prefix + (False, True, True), prefix + (True, False, True),
        prefix + (False, True, True),
    )
    for start in (0, 1, 2, 3, base):
        for stream in streams:
            yield window_from_ticks(start, stream)
    rng = Random(341)
    for _ in range(2048):
        yield Planes(*(rng.getrandbits(32) for _ in range(5)))


def rotor_cycle(shift, period, rule):
    """One-LSB post-kick cycle for s=4,5, separate from the phase statistic."""
    if shift not in (4, 5) or period not in (2, 4) or rule not in ("shift", "truncate"):
        raise ValueError("expected s=4/5, P=2/4 and shift/truncate")
    divisor = 1 << shift

    def damp(value):
        if rule == "shift":
            return value - (value >> shift)
        magnitude = (abs(value) * (divisor - 1)) // divisor
        return -magnitude if value < 0 else magnitude

    state = (0, 0)
    seen = {}
    while state not in seen:
        seen[state] = len(seen)
        x, y = state
        for _ in range(period):
            x, y = -damp(y), damp(x)
        state = (x + 1, y)
    return tuple(item for item, index in seen.items() if index >= seen[state])


def _power_of_two(exp):
    return Fraction(1 << exp) if exp >= 0 else Fraction(1, 1 << -exp)


def _nearest_even(value):
    quotient, remainder = divmod(value.numerator, value.denominator)
    doubled = remainder << 1
    return quotient + int(doubled > value.denominator or
                          (doubled == value.denominator and quotient & 1))


def _ieee_bits(value, fraction_bits):
    """Round an exact finite value to BF16 (7) or FP32 (23), nearest-even."""
    magnitude = abs(Fraction(value))
    sign = int(value < 0) << (fraction_bits + 8)
    if magnitude == 0:
        return sign
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    exponent -= int(magnitude < _power_of_two(exponent))
    exponent = max(-126, exponent)
    significand = _nearest_even(magnitude / _power_of_two(exponent - fraction_bits))
    if significand == 1 << (fraction_bits + 1):
        significand >>= 1
        exponent += 1
    if exponent > 127:
        raise OverflowError("finite IEEE result overflow")
    implicit = 1 << fraction_bits
    if significand < implicit:
        return sign | significand
    return sign | ((exponent + 127) << fraction_bits) | (significand - implicit)


def _ieee_value(bits, fraction_bits):
    if type(bits) is not int or not 0 <= bits < 1 << (fraction_bits + 9):
        raise ValueError("bad IEEE bit pattern")
    exponent = (bits >> fraction_bits) & 255
    if exponent == 255:
        raise ValueError("nonfinite IEEE value")
    significand = bits & ((1 << fraction_bits) - 1)
    if exponent:
        significand |= 1 << fraction_bits
    value = significand * _power_of_two(max(1, exponent) - 127 - fraction_bits)
    return -value if bits >> (fraction_bits + 8) else value


def bf16_bits(value):
    return _ieee_bits(value, 7)


def bf16_value(bits):
    return _ieee_value(bits, 7)


def _fp32(value):
    return _ieee_value(_ieee_bits(value, 23), 23)


def ordered_dot_bf16(terms):
    """Emulate FP32 FMA per term, then a single BF16 store with nearest-even."""
    acc = Fraction(0)
    for weight, activation in terms:
        if activation:
            acc = _fp32(weight * activation + acc)
    return bf16_bits(acc)


def sparse_relu2_bf16(up_bits, qweights, scales, apply_relu2=True):
    """One row/column in ascending original k, with a FP32 ReLU² intermediate."""
    def terms():
        for bits, weight, scale in zip(up_bits, qweights, scales, strict=True):
            up = bf16_value(bits)
            activation = _fp32(max(0, up) ** 2) if apply_relu2 else up
            yield weight * scale, activation
    return ordered_dot_bf16(terms())


def bounded_int32_dot(weights, activation_units):
    """Exact common-scale quantized dot, valid for any order if sum |term| fits."""
    terms = []
    for weight, units in zip(weights, activation_units, strict=True):
        if type(weight) is not int or type(units) is not int:
            raise ValueError("integer factors required")
        terms.append(weight * units)
    if sum(map(abs, terms)) > INT32_MAX:
        raise OverflowError("absolute product sum exceeds int32 bound")
    return sum(terms)


def min_tie_margin(top_two):
    """Return min_t |logit_1 - logit_2| as Fraction from numeric pairs."""
    return min(abs(Fraction(first) - Fraction(second)) for first, second in top_two)


def stable_bf16_winner(token_logits):
    """Select the greatest finite BF16 logit, breaking exact ties by lowest token ID."""
    return min(token_logits, key=lambda item: (-bf16_value(item[1]), item[0]))[0]
