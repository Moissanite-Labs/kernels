"""Exact rational gates that zero the score, and a smoothed geometric mean over slices.

No gate decision uses a float. A gate that could not have failed is reported as failed.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .core import ExactNumber, HarnessError, fraction_text, require, to_fraction

VERDICT_SCHEMA = "counterfactual_harness.verdict.v1"
GRADE_SCHEMA = "counterfactual_harness.grade.v1"

ROTATION, MIRROR, GAIN, STRETCH = "rotation", "mirror", "gain", "stretch"
STANDARD_PERTURBATIONS = (ROTATION, MIRROR, GAIN, STRETCH)

DEFAULT_EPS = Fraction(1, 20)
DEFAULT_PLACES = 12
MAX_SLICES = 1024


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    metric: Fraction
    bound: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed, "metric": fraction_text(self.metric),
            "bound": self.bound, "detail": self.detail,
        }


def decoy_collapse_gate(
    real_score: ExactNumber,
    decoy_score: ExactNumber,
    max_decoy_ratio: ExactNumber,
    chance: ExactNumber = 0,
) -> GateResult:
    """Pass only if the decoy score falls to chance plus ``ratio`` of the real excess.

    The distance from ``chance`` counts, so a strong negative correlation is no collapse.
    With the default ``chance=0`` the bound is ``abs(decoy_score) <= ratio * real_score``.
    On a balanced table with ``n`` classes a uniform random guess scores ``1/n`` by
    construction. Pass that analytic value as ``chance`` so a solver that cannot beat
    random guessing is not falsely failed.
    """
    real, decoy = to_fraction(real_score, "real_score"), to_fraction(decoy_score, "decoy_score")
    ratio = to_fraction(max_decoy_ratio, "max_decoy_ratio")
    baseline = to_fraction(chance, "chance")
    require(0 <= ratio < 1, "VACUOUS_THRESHOLD", "max_decoy_ratio must be in [0, 1)")
    require(0 <= baseline < 1, "INVALID_CHANCE", "chance must be in [0, 1)")
    excess = real - baseline
    if excess <= 0:
        return GateResult(
            "decoy_collapse", False, abs(decoy - baseline), "real_score > chance", "no real signal to collapse"
        )
    passed = abs(decoy - baseline) <= ratio * excess
    if baseline == 0:
        detail = "decoy collapsed" if passed else "decoy score survived"
        return GateResult("decoy_collapse", passed, abs(decoy) / real, f"<= {fraction_text(ratio)}", detail)
    bound = f"<= {fraction_text(baseline)} + {fraction_text(ratio)} * ({fraction_text(real)} - {fraction_text(baseline)})"
    detail = "decoy collapsed to chance" if passed else "decoy score above chance"
    return GateResult("decoy_collapse", passed, abs(decoy - baseline) / excess, bound, detail)


def chance_collapse_gate(
    accuracy: ExactNumber, chance: ExactNumber, margin: ExactNumber
) -> GateResult:
    """Pass only if ``accuracy`` lies within ``margin`` of the analytic ``chance`` level.

    This is the explicit margin form of the decoy collapse test for balanced tables,
    where a uniform random guess has a nonzero expected score such as 1/8 on 8 classes.
    """
    acc = to_fraction(accuracy, "accuracy")
    baseline = to_fraction(chance, "chance")
    limit = to_fraction(margin, "margin")
    require(0 <= baseline < 1, "INVALID_CHANCE", "chance must be in [0, 1)")
    require(0 <= limit < 1 - baseline, "VACUOUS_THRESHOLD", "margin must leave room for a real signal")
    passed = abs(acc - baseline) <= limit
    detail = "decoy collapsed to chance" if passed else "decoy score above chance"
    return GateResult(
        "decoy_collapse", passed, abs(acc - baseline),
        f"<= {fraction_text(limit)} from {fraction_text(baseline)}", detail,
    )


def equivariance_gate(
    base_score: ExactNumber,
    perturbed_scores: Mapping[str, ExactNumber],
    max_drop: ExactNumber,
    required: Iterable[str] = (),
) -> GateResult:
    """Pass only if no perturbation lowers the score by more than ``max_drop``.

    A perturbation named in ``required`` but absent from ``perturbed_scores`` is a failure.
    """
    base, limit = to_fraction(base_score, "base_score"), to_fraction(max_drop, "max_drop")
    require(limit >= 0, "INVALID_THRESHOLD", "max_drop must not be negative")
    require(bool(perturbed_scores), "NO_PERTURBATIONS", "at least one perturbed score is needed")
    drops = {name: base - to_fraction(score, name) for name, score in perturbed_scores.items()}
    worst = max(drops.values())
    bound = f"<= {fraction_text(limit)}"
    missing = sorted(set(required) - set(drops))
    if missing:
        return GateResult("equivariance", False, worst, bound, "missing: " + ", ".join(missing))
    if limit >= base:
        return GateResult("equivariance", False, worst, bound, "vacuous: a total collapse would pass")
    failed = sorted(name for name, drop in drops.items() if drop > limit)
    detail = "violated by: " + ", ".join(failed) if failed else f"{len(drops)} perturbations held"
    return GateResult("equivariance", not failed, worst, bound, detail)


def positive_control_gate(control_score: ExactNumber, min_control: ExactNumber) -> GateResult:
    """Pass only if a case known to be good is recognised as good by the same metric."""
    control, minimum = to_fraction(control_score, "control_score"), to_fraction(min_control, "min_control")
    require(minimum > 0, "VACUOUS_THRESHOLD", "min_control must be positive")
    passed = control >= minimum
    detail = "control detected" if passed else "metric missed a known positive"
    return GateResult("positive_control", passed, control, f">= {fraction_text(minimum)}", detail)


def frame_parity_gate(expected_count: int, actual_count: int) -> GateResult:
    """Pass only if every expected frame was scored, no more and no fewer."""
    for name, value in (("expected_count", expected_count), ("actual_count", actual_count)):
        valid = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        require(valid, "INVALID_COUNT", f"{name} must be a non-negative integer")
    require(expected_count > 0, "VACUOUS_THRESHOLD", "expected_count must be positive")
    passed = expected_count == actual_count
    detail = "counts match" if passed else "frames were dropped or added"
    return GateResult("frame_parity", passed, Fraction(actual_count), f"== {expected_count}", detail)


@dataclass(frozen=True)
class Slice:
    """One difficulty slice. ``nop_floor`` is what doing nothing scores."""

    id: str
    raw: ExactNumber
    nop_floor: ExactNumber = 0
    physical_ceiling: ExactNumber = 1


@dataclass(frozen=True)
class SliceScore:
    """``score`` is the true value rounded down to ``places`` decimals.

    The true value is ``product ** (1 / slice_count) - eps``, which is usually irrational.
    It lies in ``[score, score + 10**-places)`` and equals ``score`` when ``exact``.
    """

    score: Fraction
    final_score: Fraction
    gate_multiplier: int
    product: Fraction
    slice_count: int
    eps: Fraction
    places: int
    exact: bool
    normalized: tuple[tuple[str, Fraction], ...]
    above_ceiling: tuple[str, ...]


def integer_root(value: int, degree: int) -> int:
    """Largest ``r`` with ``r ** degree <= value``, by integer Newton iteration."""
    require(value >= 0 and degree >= 1, "INVALID_ROOT", "need value >= 0 and degree >= 1")
    if value < 2 or degree == 1:
        return value
    guess: int = 1 << -(-value.bit_length() // degree)  # Never below the true root.
    while True:
        power: int = guess ** (degree - 1)
        better = ((degree - 1) * guess + value // power) // degree
        if better >= guess:
            return guess
        guess = better


def decimal_text(value: Fraction, places: int) -> str:
    """Fixed-point text of a non-negative value, rounded down."""
    scaled = value.numerator * 10**places // value.denominator
    whole, rest = divmod(scaled, 10**places)
    return f"{whole}.{rest:0{places}d}" if places else str(whole)


def normalize_slice(item: Slice) -> tuple[Fraction, bool]:
    """Map ``[floor, ceiling]`` to ``[0, 1]`` with clamping. Also reports raw > ceiling."""
    raw = to_fraction(item.raw, f"{item.id}.raw")
    floor = to_fraction(item.nop_floor, f"{item.id}.nop_floor")
    ceiling = to_fraction(item.physical_ceiling, f"{item.id}.physical_ceiling")
    require(floor < ceiling, "INVALID_SLICE", f"{item.id}: nop_floor must be below physical_ceiling")
    scaled = (raw - floor) / (ceiling - floor)
    return min(Fraction(1), max(Fraction(0), scaled)), raw > ceiling


def smoothed_slice_geomean(
    slices: Sequence[Slice],
    eps: ExactNumber = DEFAULT_EPS,
    gates: Sequence[GateResult] = (),
    places: int = DEFAULT_PLACES,
) -> SliceScore:
    """Geometric mean of ``s_i + eps``, minus ``eps``, times zero if any gate failed."""
    smoothing = to_fraction(eps, "eps")
    require(0 < smoothing <= 1, "INVALID_EPS", "eps must be in (0, 1]")
    require(1 <= len(slices) <= MAX_SLICES, "INVALID_SLICE", f"need 1 to {MAX_SLICES} slices")
    require(len({item.id for item in slices}) == len(slices), "INVALID_SLICE", "duplicate slice id")
    require(0 <= places <= 50, "INVALID_PLACES", "places must be in [0, 50]")

    normalized: list[tuple[str, Fraction]] = []
    above: list[str] = []
    numerator = denominator = 1
    for item in slices:
        value, exceeded = normalize_slice(item)
        normalized.append((item.id, value))
        if exceeded:
            above.append(item.id)
        term = value + smoothing
        numerator *= term.numerator
        denominator *= term.denominator
    product, count = Fraction(numerator, denominator), len(slices)

    # Largest integer m with (m / 10**places + eps) ** count <= product.
    unit = 10**places
    scale = smoothing.denominator * unit
    root = integer_root(product.numerator * scale**count // product.denominator, count)
    m = (root - smoothing.numerator * unit) // smoothing.denominator
    score = Fraction(m, unit)
    multiplier = int(all(gate.passed for gate in gates))
    return SliceScore(
        score=score, final_score=score * multiplier, gate_multiplier=multiplier, product=product,
        slice_count=count, eps=smoothing, places=places, exact=(score + smoothing) ** count == product,
        normalized=tuple(normalized), above_ceiling=tuple(above),
    )


# --------------------------------------------------------------------------- verdict files


def _fields(value: Any, where: str, needed: set[str], optional: frozenset[str] = frozenset()) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HarnessError("INVALID_VERDICT", f"{where} must be an object")
    missing, unknown = sorted(needed - set(value)), sorted(set(value) - needed - optional)
    require(not missing, "INVALID_VERDICT", f"{where} is missing {missing}")
    require(not unknown, "INVALID_VERDICT", f"{where} has unknown keys {unknown}")
    return value


def _names(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(name, str) for name in value):
        raise HarnessError("INVALID_VERDICT", f"{where} must be a non-empty list of strings")
    return value


def grade_verdict(payload: Any) -> dict[str, Any]:
    """Grade a parsed verdict. All four gates must be present; unknown keys are refused."""
    top = _fields(payload, "verdict", {"schema", "slices", "gates"}, frozenset({"eps"}))
    require(top["schema"] == VERDICT_SCHEMA, "INVALID_VERDICT", f"schema must be {VERDICT_SCHEMA}")
    spec = _fields(top["gates"], "gates", {"decoy_collapse", "equivariance", "positive_control", "frame_parity"})

    decoy = _fields(
        spec["decoy_collapse"], "decoy_collapse",
        {"real_score", "decoy_score", "max_decoy_ratio"}, frozenset({"chance"}),
    )
    equivariance = _fields(
        spec["equivariance"], "equivariance", {"base_score", "perturbed_scores", "max_drop"}, frozenset({"required"})
    )
    if not isinstance(equivariance["perturbed_scores"], dict):
        raise HarnessError("INVALID_VERDICT", "perturbed_scores must be an object")
    required = _names(equivariance.get("required", list(STANDARD_PERTURBATIONS)), "required")
    control = _fields(spec["positive_control"], "positive_control", {"control_score", "min_control"})
    parity = _fields(spec["frame_parity"], "frame_parity", {"expected_count", "actual_count"})
    gates = (
        decoy_collapse_gate(**decoy),
        equivariance_gate(
            equivariance["base_score"], equivariance["perturbed_scores"], equivariance["max_drop"], required
        ),
        positive_control_gate(**control),
        frame_parity_gate(**parity),
    )

    if not isinstance(top["slices"], list):
        raise HarnessError("INVALID_VERDICT", "slices must be a list")
    slices = []
    for index, entry in enumerate(top["slices"]):
        row = _fields(entry, f"slices[{index}]", {"id", "raw", "nop_floor", "physical_ceiling"})
        require(isinstance(row["id"], str), "INVALID_VERDICT", f"slices[{index}].id must be a string")
        slices.append(Slice(**row))
    result = smoothed_slice_geomean(slices, top.get("eps", DEFAULT_EPS), gates)

    return {
        "schema": GRADE_SCHEMA,
        "all_gates_passed": result.gate_multiplier == 1,
        "gates": {gate.name: gate.to_dict() for gate in gates},
        "eps": fraction_text(result.eps),
        "slice_count": result.slice_count,
        "normalized_slices": {name: fraction_text(value) for name, value in result.normalized},
        "slices_above_ceiling": list(result.above_ceiling),
        "smoothed_product": fraction_text(result.product),
        "ungated_score": decimal_text(result.score, result.places),
        "score_is_exact": result.exact,
        "final_score": decimal_text(result.final_score, result.places),
    }
