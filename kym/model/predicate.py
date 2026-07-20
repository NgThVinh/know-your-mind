from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass


class Predicate(ABC):
    """A gating precondition over answer history.

    An Attribute may carry a `precondition`; the attribute is eligible to be
    asked only while its predicate `holds` against the answers collected so far.
    The engine (Milestone 1.4) is the real consumer; 1.0 only owes the type plus
    the one concrete primitive gating needs. See architecture.md section 5.
    """

    @abstractmethod
    def holds(self, answers: Mapping[str, str]) -> bool: ...


@dataclass(frozen=True)
class AnswerEquals(Predicate):
    """Holds when `attribute_id` has been answered with exactly `value`."""

    attribute_id: str
    value: str

    def holds(self, answers: Mapping[str, str]) -> bool:
        return answers.get(self.attribute_id) == self.value
