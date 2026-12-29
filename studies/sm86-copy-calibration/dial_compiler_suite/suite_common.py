"""Shared helpers for the dial compiler suite: input guards, exact integer helpers, a fixed PRNG and the check runner."""
import sys

FREE = 1 << 30                                              # "no limit" port count


class SpecError(ValueError):
    """An input is outside the model. Raised, never asserted, so python -O keeps every guard."""


def need(ok, msg):
    if not ok:
        raise SpecError(msg)


def cdiv(a, b):
    return -(-a // b)


def refuses(f, *a, **k):
    try:
        f(*a, **k)
    except SpecError:
        return True
    return False


class LCG:
    """Fixed generator, so output cannot depend on the Python version. dial_verifier tests use the same recurrence."""

    def __init__(self, seed):
        self.s = seed

    def __call__(self, n):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & (1 << 64) - 1
        return (self.s >> 33) % n


class Checks:
    """Counts passing checks; the first failure prints FAIL and exits 1."""

    def __init__(self, title):
        self.n = 0
        print(title)

    def __call__(self, tag, ok, note=""):
        if not bool(ok):
            print("FAIL", tag, note)
            sys.exit(1)
        self.n += 1
        print("ok  ", tag, f"| {note}" if note != "" else "")

    def done(self):
        print(f"ALL {self.n} CHECKS PASSED")
        return 0
