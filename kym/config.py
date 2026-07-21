"""Shared configuration constants and types for kym."""

from dataclasses import dataclass

PRIOR_ALPHA: float = 1.0


@dataclass(frozen=True)
class NaiveBayesConfig:
    """Kernel-owned config for NaiveBayesKernel -- not the engine's config."""

    confidence_threshold: float = 0.9
    prune_floor: float = 1e-4
    prior_floor: float = 1e-6


@dataclass(frozen=True)
class EngineConfig:
    """Engine-owned config (NOT the kernel's config). See architecture.md section 11."""

    max_questions: int | None = None
    learn_injection_rate: float = 0.0


@dataclass(frozen=True)
class LearnerConfig:
    """Learner-owned config. No fields yet -- reserved for future learner
    knobs (e.g. a count cap) in a later milestone; kept now only to freeze
    Learner.__init__'s signature. See architecture.md section 11.
    """
