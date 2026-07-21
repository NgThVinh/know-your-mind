from dataclasses import dataclass, field

from kym.config import PRIOR_ALPHA
from kym.model.enums import CellState
from kym.model.provenance import Provenance

# ponytail: state() thresholds are tunable. They derive CellState from the count
# vector ALONE (a Cell does not know the prior). The prior shape they implicitly
# reference is pinned in 1.1 (prior-on-read) and 1.5 (floor epsilon); revisit
# these defaults once those land.
NA_VALUE = "not_applicable"
NA_DOMINANCE = 0.5
MIN_CONFIDENCE_OBSERVED = 1.0


@dataclass
class Cell:
    """A single (object, attribute) Dirichlet count cell.

    Stores raw counts per value plus an audit trail of provenance. `mean` is a
    Dirichlet posterior mean with a symmetric prior alpha=PRIOR_ALPHA > 0:
    mean(v) = (counts.get(v,0)+alpha) / (N + alpha*|value_space|) for v in
    value_space, so every value has strictly positive mass -- an unobserved
    cell (N=0) reads as UNIFORM (1/|value_space|), never zero. This is what
    prevents hard elimination: `mean` is never 0 for a value the attribute
    actually has, so no object can ever contribute exactly zero evidence.
    `confidence` measures only observed mass N, excluding alpha -- the prior
    is not evidence. See architecture.md sections 2 and 3.
    """

    counts: dict[str, float] = field(default_factory=dict)
    provenance: list[Provenance] = field(default_factory=list)
    value_space: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        assert self.value_space, (  # noqa: S101
            "Cell.value_space must be non-empty; use store.get_cell to synthesize ignorance cells"
        )

    def mean(self, value: str) -> float:
        if value not in self.value_space:
            return 0.0
        total = self.confidence()
        denominator = total + PRIOR_ALPHA * len(self.value_space)
        return (self.counts.get(value, 0.0) + PRIOR_ALPHA) / denominator

    def confidence(self) -> float:
        return sum(self.counts.values())

    def state(self) -> CellState:
        # Order matters: NA dominance is checked first (architecture.md section 2).
        if self.mean(NA_VALUE) >= NA_DOMINANCE:
            return CellState.NOT_APPLICABLE
        if self.confidence() <= MIN_CONFIDENCE_OBSERVED:
            return CellState.UNOBSERVED
        return CellState.OBSERVED
