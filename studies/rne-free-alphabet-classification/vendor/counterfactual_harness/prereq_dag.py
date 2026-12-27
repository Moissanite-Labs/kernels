"""Milestone credit that is paid only when every prerequisite has been verified."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .core import ExactNumber, require, to_fraction


@dataclass(frozen=True)
class Milestone:
    """``score`` is in [0, 1]. The milestone itself is met when ``score >= pass_mark``."""

    id: str
    score: ExactNumber
    requires: tuple[str, ...] = ()
    weight: ExactNumber = 1
    pass_mark: ExactNumber = 1


@dataclass(frozen=True)
class DagScore:
    """``ungrounded`` lists milestones that were met without verified prerequisites."""

    total: Fraction
    credit: dict[str, Fraction]
    verified: frozenset[str]
    blocked_by: dict[str, tuple[str, ...]]
    ungrounded: tuple[str, ...]


def score_prerequisite_dag(milestones: Iterable[Milestone]) -> DagScore:
    """Propagate credit in topological order and return the exact weighted total.

    A milestone earns ``weight * score`` if all its prerequisites are verified, else zero.
    It is verified if it meets its own pass mark and all its prerequisites are verified,
    so one failed step removes the credit of everything that depends on it.
    """
    items = list(milestones)
    nodes = {item.id: item for item in items}
    require(bool(nodes), "EMPTY_DAG", "at least one milestone is needed")
    require(len(nodes) == len(items), "DUPLICATE_MILESTONE", "milestone ids must be unique")

    waiting: dict[str, int] = {}
    dependants: dict[str, list[str]] = {name: [] for name in nodes}
    for name, node in nodes.items():
        require(not isinstance(node.requires, str), "INVALID_PREREQUISITE", f"{name}: requires must be a tuple")
        unknown = sorted(set(node.requires) - set(nodes))
        require(not unknown, "INVALID_PREREQUISITE", f"{name} requires unknown milestones {unknown}")
        upstream = set(node.requires)
        waiting[name] = len(upstream)
        for parent in upstream:
            dependants[parent].append(name)

    credit: dict[str, Fraction] = {}
    verified: set[str] = set()
    blocked_by: dict[str, tuple[str, ...]] = {}
    ungrounded: list[str] = []
    total_weight = Fraction(0)
    ready = [name for name, count in waiting.items() if count == 0]
    while ready:
        name = ready.pop()
        node = nodes[name]
        score = to_fraction(node.score, f"{name}.score")
        weight = to_fraction(node.weight, f"{name}.weight")
        mark = to_fraction(node.pass_mark, f"{name}.pass_mark")
        require(0 <= score <= 1, "INVALID_MILESTONE", f"{name}: score must be in [0, 1]")
        require(weight > 0, "INVALID_MILESTONE", f"{name}: weight must be positive")
        require(0 < mark <= 1, "INVALID_MILESTONE", f"{name}: pass_mark must be in (0, 1]")
        total_weight += weight
        blockers = tuple(sorted(set(node.requires) - verified))
        credit[name] = Fraction(0) if blockers else weight * score
        if blockers:
            blocked_by[name] = blockers
            if score >= mark:
                ungrounded.append(name)
        elif score >= mark:
            verified.add(name)
        for child in dependants[name]:
            waiting[child] -= 1
            if waiting[child] == 0:
                ready.append(child)
    require(len(credit) == len(nodes), "CYCLIC_DAG", "prerequisites contain a cycle")
    total = sum(credit.values(), Fraction(0)) / total_weight
    return DagScore(total, credit, frozenset(verified), blocked_by, tuple(sorted(ungrounded)))
