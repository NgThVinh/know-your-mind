from enum import Enum


class AttributeKind(Enum):
    """Whether an attribute is objective (stable) or experiential (drifts).

    Controls the forgetting factor gamma during learning: OBJECTIVE attributes
    do not forget (gamma = 1); EXPERIENTIAL attributes decay so recent evidence
    weighs more. See architecture.md section 6.
    """

    OBJECTIVE = "objective"
    EXPERIENTIAL = "experiential"


class CellState(Enum):
    """The three states a Cell can be in, derived from its count vector.

    See architecture.md section 2.
    """

    OBSERVED = "observed"
    NOT_APPLICABLE = "not_applicable"
    UNOBSERVED = "unobserved"
