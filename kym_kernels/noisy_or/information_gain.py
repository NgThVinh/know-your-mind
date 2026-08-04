import math

from kym_kernels.noisy_or.inference import variational_update
from kym_kernels.noisy_or.params import NoisyORParams


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def _total_entropy(marginals: dict[str, float]) -> float:
    return sum(_binary_entropy(m) for m in marginals.values())


def expected_information_gain(  # noqa: PLR0913
    params: NoisyORParams,
    current_marginals: dict[str, float],
    evidence_pos: frozenset[str],
    evidence_neg: frozenset[str],
    attribute_id: str,
    max_iter: int,
    tol: float,
    damping: float = 1.0,
) -> float:
    """Expected reduction in summed marginal entropy from asking attribute_id
    (docs/noisy-or-kernel-spec.md sec 5). Non-negative by construction (clamped
    for numerical safety)."""
    h_current = _total_entropy(current_marginals)

    parents = params.parents.get(attribute_id, frozenset())
    prod = 1.0
    for disease_id in parents:
        prod *= (1 - params.q[(disease_id, attribute_id)]) ** current_marginals[disease_id]
    p_on = 1 - (1 - params.leak.get(attribute_id, 0.0)) * prod
    p_off = 1 - p_on

    mu_on, _ = variational_update(
        params, evidence_pos | {attribute_id}, evidence_neg, max_iter, tol, damping
    )
    mu_off, _ = variational_update(
        params, evidence_pos, evidence_neg | {attribute_id}, max_iter, tol, damping
    )
    h_on = _total_entropy(mu_on)
    h_off = _total_entropy(mu_off)

    return max(h_current - (p_on * h_on + p_off * h_off), 0.0)
