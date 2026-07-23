from dataclasses import dataclass

from kym.kernel.base import BeliefState
from kym_kernels.noisy_or.params import NoisyORParams


@dataclass
class NoisyORBelief(BeliefState):
    """Opaque to the engine (invariant 1) -- only NoisyORKernel reads these fields.
    marginals are INDEPENDENT per-disease probabilities, not a normalized
    distribution: diseases are independent binary switches, not mutually
    exclusive candidates. See docs/noisy-or-kernel-spec.md."""

    marginals: dict[str, float]
    evidence_pos: frozenset[str]
    evidence_neg: frozenset[str]
    params: NoisyORParams
    last_delta: float = 0.0
