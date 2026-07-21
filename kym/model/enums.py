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


class SessionMode(Enum):
    """What kind of session the engine is running.

    GUESS: identify the single best object. RECOMMEND: surface a ranked set.
    LEARN: use learning-optimized question selection. All three are treated
    identically by the engine in Milestone 1.4 (mode-specific behavior is a
    later concern). See architecture.md section 5.
    """

    GUESS = "guess"
    RECOMMEND = "recommend"
    LEARN = "learn"


class OutcomeStatus(Enum):
    """How a session ended, and what it means for learning.

    CONFIRMED: guess correct -> learn onto the confirmed object.
    CORRECTED: guess wrong -> learn onto the true object (target_object_id).
    ACCEPTED: recommend chosen -> light-weight learn onto the choice.
    ABANDONED: user quit -> no learning.
    See architecture.md section 11.
    """

    CONFIRMED = "confirmed"
    CORRECTED = "corrected"
    ACCEPTED = "accepted"
    ABANDONED = "abandoned"
