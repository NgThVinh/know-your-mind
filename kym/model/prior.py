from dataclasses import dataclass


@dataclass(frozen=True)
class Prior:
    """Per-object prior weight and optional demographic strata.

    See architecture.md section 2. `strata` lets domains (Phase 2) bias priors by
    demographics; the core treats it as opaque data.
    """

    object_id: str
    weight: float = 1.0
    strata: dict[str, str] | None = None
