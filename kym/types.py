from dataclasses import dataclass

from kym.model.enums import OutcomeStatus

_REQUIRES_TARGET = frozenset(
    {OutcomeStatus.CONFIRMED, OutcomeStatus.CORRECTED, OutcomeStatus.ACCEPTED}
)


@dataclass(frozen=True)
class SessionOutcome:
    """How a session ended, resolved by the caller (never by Learner).

    `target_object_id` is required for CONFIRMED/CORRECTED/ACCEPTED because
    resolving "the top-ranked object" requires reading a BeliefState, which
    only a kernel may interpret (invariant 1). The caller already holds the
    KernelResult from engine.result(session) and resolves the id there.
    See architecture.md section 11.
    """

    status: OutcomeStatus
    target_object_id: str | None = None

    def __post_init__(self) -> None:
        if self.status in _REQUIRES_TARGET and self.target_object_id is None:
            msg = f"target_object_id is required for status {self.status}"
            raise ValueError(msg)
