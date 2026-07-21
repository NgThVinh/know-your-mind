from abc import ABC, abstractmethod

_MATCH = 0.85
_MISMATCH = 0.15
_HEDGE_TOWARD = 0.65
_HEDGE_AWAY = 0.35
_UNKNOWN = 1.0

_NA = "not_applicable"


class LikelihoodModel(ABC):
    """P(user says `answer` | object's true value is `stored_value`). Soft -- never 0.

    No Attribute/value_space/kind in the signature: dispatch is on the answer
    token alone. This is why "probably_yes"/"probably_no"/"unknown" are
    reserved response-scale tokens that must never appear in any
    Attribute.value_space -- see architecture.md section 11.
    """

    @abstractmethod
    def likelihood(self, stored_value: str, answer: str) -> float: ...


class SoftLikelihood(LikelihoodModel):
    """The default LikelihoodModel.

    Binary hedge scale (yes/probably_yes/unknown/probably_no/no) plus
    categorical (answer == stored_value, or "unknown"). "unknown" always
    contributes no evidence (1.0 for every stored_value). not_applicable
    under any definite or hedged binary answer is treated as an ordinary
    mismatch (0.15) -- it has no polarity to lean toward.
    """

    def likelihood(self, stored_value: str, answer: str) -> float:
        if answer == "unknown":
            return _UNKNOWN
        if answer in ("probably_yes", "probably_no"):
            # ponytail: merge symmetric hedge branches to stay under PLR0911
            target = "yes" if answer == "probably_yes" else "no"
            if stored_value == target:
                return _HEDGE_TOWARD
            if stored_value in ("yes", "no"):
                return _HEDGE_AWAY
            return _MISMATCH
        return _MATCH if answer == stored_value else _MISMATCH
