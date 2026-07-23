from dataclasses import dataclass

from kym.storage.base import KnowledgeStore
from kym_kernels.noisy_or.config import NoisyORConfig

_BINARY_VALUE_SPACE = ("yes", "no")


@dataclass(frozen=True)
class NoisyORParams:
    """Kernel-private parameterization derived from the store's raw counts
    (invariant 3: never written back to storage). See
    docs/noisy-or-kernel-spec.md sec 3.

    frozen=True blocks re-assigning q/leak/prior/parents, not mutating their
    dict contents -- fine today, these are built once by parameterize() and
    never touched again; revisit if a caller ever needs to hold one across
    concurrent writers."""

    q: dict[tuple[str, str], float]  # (disease_id, attribute_id) -> causal strength
    leak: dict[str, float]  # attribute_id -> background rate, only for attributes with an edge
    prior: dict[str, float]  # disease_id -> prevalence, normalized to a simplex
    parents: dict[str, frozenset[str]]  # attribute_id -> {disease_ids with an observed edge to it}


def parameterize(
    store: KnowledgeStore,
    candidates: set[str],
    priors: dict[str, float],
    config: NoisyORConfig,
) -> NoisyORParams:
    """Read raw counts for `candidates` and derive q/leak/prior/parents.

    Only (disease, attribute) pairs with an OBSERVED cell (confidence() > 0)
    become edges: an unobserved pair is structural inapplicability (mirrors
    DDXPlus ingestion's own semantics), not a q=0.5 link -- treating every
    schema attribute as connected to every disease would inject a meaningless
    "50% causal strength" into the product term for attributes a disease was
    never actually evaluated on. Only attributes whose value_space is exactly
    yes/no are modeled as noisy-OR findings (see this plan's Global Constraints
    on SEX and other non-binary attributes).
    """
    q: dict[tuple[str, str], float] = {}
    parents: dict[str, set[str]] = {}
    for disease_id in candidates:
        for attribute in store.list_attributes():
            if tuple(attribute.value_space) != _BINARY_VALUE_SPACE:
                continue
            cell = store.get_cell(disease_id, attribute.id)
            if cell.confidence() <= 0:
                continue
            q[(disease_id, attribute.id)] = cell.mean("yes")
            parents.setdefault(attribute.id, set()).add(disease_id)

    leak = {
        attribute_id: config.leak_overrides.get(attribute_id, config.default_leak)
        for attribute_id in parents
    }

    floored = {d: max(priors.get(d, 0.0), config.prior_floor) for d in candidates}
    total = sum(floored.values())
    prior = {d: v / total for d, v in floored.items()}

    return NoisyORParams(
        q=q,
        leak=leak,
        prior=prior,
        parents={attribute_id: frozenset(ds) for attribute_id, ds in parents.items()},
    )
