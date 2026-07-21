from abc import ABC, abstractmethod
from collections.abc import Mapping

from kym.model.attribute import Attribute


class GatingPolicy(ABC):
    """Decides whether an attribute may be asked given the answer history.

    Gating uses only `answers` (answer history) -- kernel-agnostic -- so it
    stays clean in the core. See architecture.md section 5.
    """

    @abstractmethod
    def is_eligible(self, attribute: Attribute, answers: Mapping[str, str]) -> bool: ...


class PreconditionGating(GatingPolicy):
    """The default gating: an attribute is eligible if it has no precondition,
    or its precondition's clauses are satisfied by the answers so far.
    """

    def is_eligible(self, attribute: Attribute, answers: Mapping[str, str]) -> bool:
        if attribute.precondition is None:
            return True
        return attribute.precondition.evaluate(answers)
