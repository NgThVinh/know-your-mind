from dataclasses import dataclass, field


@dataclass(frozen=True)
class NoisyORConfig:
    """Tuning knobs for NoisyORKernel. Package-private -- never added to kym/config.py
    (invariant 2: kernels are self-contained, the core never knows kernel-specific config)."""

    # Variational inference
    variational_max_iter: int = 500
    variational_tol: float = 1e-6
    # Damping factor for in-place Gauss-Seidel updates (0 < damping <= 1).
    # Lower values improve stability on large, highly-coupled stores at the cost
    # of slower convergence. 0.5 is a conservative default that converges reliably
    # on the demo and DDXPlus stores without overshoot.
    variational_damping: float = 0.5

    # Leak: P(finding present | no modeled disease active). Must be > 0 (invariant 4 --
    # a zero leak would make a symptom's absence-without-cause impossible, i.e. a hard
    # elimination of every state that doesn't include a modeled cause).
    default_leak: float = 0.05
    leak_overrides: dict[str, float] = field(default_factory=dict)

    # Priors
    prior_floor: float = 1e-6

    # is_conclusive: differential is "stable and narrow", not NB's top>threshold.
    # stability_delta must stay >> variational_tol -- update() always runs inference
    # to convergence (last_delta < variational_tol), so stability_delta only guards
    # against genuine non-convergence, never against marginals "still moving".
    stability_delta: float = 0.01
    significance_threshold: float = 0.05
    narrow_k: int = 5
    # Verified against the real ~49-disease DDXPlus store: with near-uniform priors
    # (~1/49 each), a single answer only pushes the CONNECTED diseases down, so
    # narrow_count reads as trivially "narrow" from the very first question --
    # is_conclusive would otherwise stop the session after one answer. This floor
    # requires real accumulated evidence before "narrow" is trusted at all.
    min_evidence_count: int = 8

    # advise_pruning: conservative floor -- a low-mu disease can rise via
    # explaining-away, so pruning must not destroy that recovery path.
    prune_hard_floor: float = 1e-6
