"""Exact rational perturbations for checking a solver without any labels."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from .core import ExactNumber, require, to_fraction
from .gates import GAIN, MIRROR, ROTATION, STRETCH

Matrix = tuple[tuple[Fraction, ...], ...]
Point = tuple[Fraction, ...]
Points = tuple[Point, ...]


def stretch(factors: Sequence[ExactNumber]) -> Matrix:
    """Diagonal scaling, one non-zero factor per axis."""
    values = [to_fraction(factor, "factor") for factor in factors]
    require(bool(values) and all(values), "INVALID_TRANSFORM", "factors must be non-zero")
    return tuple(
        tuple(value if row == column else Fraction(0) for column in range(len(values)))
        for row, value in enumerate(values)
    )


def gain(dimension: int, factor: ExactNumber) -> Matrix:
    """The same scale on every axis."""
    return stretch([factor] * dimension)


def mirror(dimension: int, axis: int = 0) -> Matrix:
    """Flip one axis. The determinant is -1."""
    require(0 <= axis < dimension, "INVALID_TRANSFORM", "axis out of range")
    return stretch([-1 if index == axis else 1 for index in range(dimension)])


def rotation(dimension: int, axes: tuple[int, int] = (0, 1), triple: tuple[int, int, int] = (3, 4, 5)) -> Matrix:
    """Rotate one plane by the angle of a Pythagorean triple, so every entry is rational."""
    a, b, c = triple
    first, second = axes
    require(c != 0 and a * a + b * b == c * c, "INVALID_TRANSFORM", "not a Pythagorean triple")
    in_range = 0 <= first < dimension and 0 <= second < dimension and first != second
    require(in_range, "INVALID_TRANSFORM", "need two distinct axes in range")
    rows = [list(row) for row in stretch([1] * dimension)]
    rows[first][first] = rows[second][second] = Fraction(a, c)
    rows[first][second], rows[second][first] = Fraction(-b, c), Fraction(b, c)
    return tuple(tuple(row) for row in rows)


def determinant(matrix: Matrix) -> Fraction:
    rows, result = [list(row) for row in matrix], Fraction(1)
    for column in range(len(rows)):
        pivot = next((index for index in range(column, len(rows)) if rows[index][column]), None)
        if pivot is None:
            return Fraction(0)
        if pivot != column:
            rows[column], rows[pivot] = rows[pivot], rows[column]
            result = -result
        result *= rows[column][column]
        for index in range(column + 1, len(rows)):
            ratio = rows[index][column] / rows[column][column]
            rows[index] = [x - ratio * y for x, y in zip(rows[index], rows[column])]
    return result


def apply(matrix: Matrix, points: Points) -> Points:
    require(all(len(point) == len(matrix) for point in points), "INVALID_TRANSFORM", "dimension mismatch")
    return tuple(
        tuple(sum((a * x for a, x in zip(row, point)), Fraction(0)) for row in matrix) for point in points
    )


def standard_suite(dimension: int) -> dict[str, Matrix]:
    """A rotation, a mirror flip, a 3x gain and a 13/10 stretch along the first axis."""
    return {
        ROTATION: rotation(dimension),
        MIRROR: mirror(dimension),
        GAIN: gain(dimension, 3),
        STRETCH: stretch([Fraction(13, 10)] + [1] * (dimension - 1)),
    }


def invariance_scores(
    solver: Callable[[Points], Any], samples: Sequence[Points], transforms: Mapping[str, Matrix]
) -> dict[str, Fraction]:
    """Share of samples whose answer is unchanged by each transform. Needs no labels."""
    require(bool(samples), "NO_SAMPLES", "at least one sample is needed")
    baseline = [solver(sample) for sample in samples]
    return {
        name: Fraction(
            sum(solver(apply(matrix, sample)) == answer for sample, answer in zip(samples, baseline)), len(samples)
        )
        for name, matrix in transforms.items()
    }
