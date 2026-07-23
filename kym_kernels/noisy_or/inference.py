import math

from kym_kernels.noisy_or.params import NoisyORParams


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _compute_xi(
    params: NoisyORParams,
    evidence: frozenset[str],
    mu: dict[str, float],
) -> dict[str, float]:
    """Per-attribute 'explaining-away' term: P(s absent | all parents off) under current mu."""
    xi: dict[str, float] = {}
    for attribute_id in evidence:
        prod = 1.0
        for disease_id in params.parents.get(attribute_id, frozenset()):
            prod *= (1 - params.q[(disease_id, attribute_id)]) ** mu[disease_id]
        xi[attribute_id] = (1 - params.leak.get(attribute_id, 0.0)) * prod
    return xi


def variational_update(
    params: NoisyORParams,
    evidence_pos: frozenset[str],
    evidence_neg: frozenset[str],
    max_iter: int,
    tol: float,
) -> tuple[dict[str, float], float]:
    """Mean-field coordinate-ascent inference over independent disease marginals
    mu_i, always recomputed from params.prior (not incrementally from a prior
    belief) -- the simplest correct approach per docs/noisy-or-kernel-spec.md
    sec 4.2/6.2. Returns (marginals, max |delta_mu| on the last iteration)."""
    diseases = list(params.prior)
    mu = dict(params.prior)
    evidence = evidence_pos | evidence_neg
    # ponytail: early-exit keeps last_delta exactly 0.0 (no fp noise from sigmoid(log-odds(prior)))
    if not evidence:
        return mu, 0.0
    _eps = 1e-9  # ponytail: symmetric clamp avoids log(0) at prior=0.0 or prior=1.0
    log_odds_prior = {
        d: math.log(max(_eps, min(p, 1 - _eps)) / max(_eps, min(1 - p, 1 - _eps)))
        for d, p in ((d, params.prior[d]) for d in diseases)
    }

    max_delta = 0.0
    for _ in range(max_iter):
        xi = _compute_xi(params, evidence, mu)

        new_mu: dict[str, float] = {}
        max_delta = 0.0
        for disease_id in diseases:
            delta = 0.0
            for attribute_id in evidence_pos:
                if disease_id not in params.parents.get(attribute_id, frozenset()):
                    continue
                xij = xi[attribute_id]
                qij = params.q[(disease_id, attribute_id)]
                delta += math.log((1 - xij * (1 - qij)) / (1 - xij))
            for attribute_id in evidence_neg:
                if disease_id not in params.parents.get(attribute_id, frozenset()):
                    continue
                delta += math.log(1 - params.q[(disease_id, attribute_id)])
            m = _sigmoid(log_odds_prior[disease_id] + delta)
            max_delta = max(max_delta, abs(m - mu[disease_id]))
            new_mu[disease_id] = m
        mu = new_mu
        if max_delta < tol:
            break
    return mu, max_delta
