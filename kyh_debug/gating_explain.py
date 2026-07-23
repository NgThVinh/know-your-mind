"""Structured reasons an attribute's gating precondition is unmet -- pure,
reads only public Attribute/Predicate/answers data. Never touches
BeliefState, never imports kym.debug (this explains eligibility, not
belief). See docs/superpowers/specs/2026-07-23-kyh-debug-web-design.md."""

from collections.abc import Mapping
from dataclasses import dataclass

from kym.model.attribute import Attribute


@dataclass(frozen=True)
class UnmetClause:
    """One failing clause of an attribute's precondition.

    `actual` is None when the clause's attribute hasn't been answered yet,
    as opposed to being answered with a disallowed value -- the frontend
    renders these two cases differently.
    """

    attribute_id: str
    expected: list[str]
    actual: str | None


def explain_gating(attribute: Attribute, answers: Mapping[str, str]) -> list[UnmetClause]:
    """Every unmet clause in `attribute`'s precondition, in clause order.
    Empty list means eligible (no precondition, or every clause satisfied)."""
    if attribute.precondition is None:
        return []
    return [
        UnmetClause(
            attribute_id=clause_attribute_id,
            expected=sorted(allowed_values),
            actual=answers.get(clause_attribute_id),
        )
        for clause_attribute_id, allowed_values in attribute.precondition.clauses
        if answers.get(clause_attribute_id) not in allowed_values
    ]
