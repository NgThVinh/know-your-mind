from dataclasses import dataclass


@dataclass(frozen=True)
class Provenance:
    """Audit record for a single count contribution to a Cell.

    Every write to a Cell appends one of these (invariant 6: provenance always).
    See architecture.md section 2.
    """

    source: str
    value: str
    weight: float
    obs_id: str | None = None
    ts: float = 0.0
