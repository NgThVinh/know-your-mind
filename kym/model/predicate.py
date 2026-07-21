from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Predicate:
    """A declarative gating condition over the answer history.

    An AND of clauses, each `(attribute_id, allowed_values)`: holds iff every
    clause's attribute was answered with a value in its allowed set. Empty
    clauses means no precondition (always eligible). Declarative on purpose
    (data, not a lambda) so it round-trips through storage. See
    architecture.md section 2.
    """

    # ponytail: frozen prevents re-assignment, not in-place mutation of the
    # list/set contents; use frozenset/tuple-of-tuples if mutation-proof
    # serialization matters later.
    clauses: list[tuple[str, set[str]]] = field(default_factory=list)

    def evaluate(self, answers: Mapping[str, str]) -> bool:
        return all(
            answers.get(attribute_id) in allowed_values
            for attribute_id, allowed_values in self.clauses
        )
