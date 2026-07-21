"""Shared configuration constants and types for kym."""

from dataclasses import dataclass

PRIOR_ALPHA: float = 1.0


@dataclass(frozen=True)
class NaiveBayesConfig:
    """Kernel-owned config for NaiveBayesKernel -- not the engine's config."""

    confidence_threshold: float = 0.9
    prune_floor: float = 1e-4
    prior_floor: float = 1e-6
