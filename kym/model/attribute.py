from dataclasses import dataclass

from kym.model.enums import AttributeKind
from kym.model.predicate import Predicate


@dataclass(frozen=True)
class Attribute:
    """A question axis with a value space and optional gating precondition.

    `value_space` lists the possible answers and (by convention) includes
    "not_applicable". `kind` controls the forgetting factor gamma during
    learning. `precondition`, if set, gates this attribute behind prior answers.
    See architecture.md section 2.
    """

    id: str
    value_space: list[str]
    kind: AttributeKind = AttributeKind.OBJECTIVE
    precondition: Predicate | None = None
    gamma: float = 1.0
