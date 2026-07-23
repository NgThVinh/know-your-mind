from typing import Any

from kym.kernel.base import BeliefState, InferenceKernel, KernelResult
from kym.storage.base import KnowledgeStore
from kym_kernels.noisy_or.belief import NoisyORBelief
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.inference import variational_update
from kym_kernels.noisy_or.information_gain import expected_information_gain
from kym_kernels.noisy_or.params import parameterize

_POSITIVE_TOKENS = frozenset({"yes", "probably_yes"})
_NEGATIVE_TOKENS = frozenset({"no", "probably_no"})


class NoisyORKernel(InferenceKernel):
    """Multi-disease noisy-OR / QMR-DT kernel. Diseases are independent binary
    switches; belief is per-disease marginals, not a normalized distribution
    over mutually-exclusive candidates (KernelResult.is_normalized=False, see
    Task 5). See docs/noisy-or-kernel-spec.md."""

    def __init__(self, store: KnowledgeStore, config: NoisyORConfig) -> None:
        self._store = store
        self._config = config

    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState:
        params = parameterize(self._store, candidates, priors, self._config)
        return NoisyORBelief(
            marginals=dict(params.prior),
            evidence_pos=frozenset(),
            evidence_neg=frozenset(),
            params=params,
            last_delta=0.0,
        )

    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState:
        assert isinstance(belief, NoisyORBelief)  # noqa: S101
        if answer in _POSITIVE_TOKENS:
            pos = set(belief.evidence_pos) | {attribute_id}
            neg = set(belief.evidence_neg) - {attribute_id}
        elif answer in _NEGATIVE_TOKENS:
            neg = set(belief.evidence_neg) | {attribute_id}
            pos = set(belief.evidence_pos) - {attribute_id}
        else:
            # "unknown", or any answer this kernel doesn't model causally (e.g. a
            # demographic like SEX's "M"/"F") -- no evidence contributed.
            return belief
        marginals, last_delta = variational_update(
            belief.params,
            frozenset(pos),
            frozenset(neg),
            self._config.variational_max_iter,
            self._config.variational_tol,
        )
        return NoisyORBelief(
            marginals=marginals,
            evidence_pos=frozenset(pos),
            evidence_neg=frozenset(neg),
            params=belief.params,
            last_delta=last_delta,
        )

    def information_gain(self, attribute_id: str, belief: BeliefState) -> float:
        assert isinstance(belief, NoisyORBelief)  # noqa: S101
        if attribute_id in belief.evidence_pos or attribute_id in belief.evidence_neg:
            return 0.0
        return expected_information_gain(
            belief.params,
            belief.marginals,
            belief.evidence_pos,
            belief.evidence_neg,
            attribute_id,
            self._config.variational_max_iter,
            self._config.variational_tol,
        )

    def result(self, belief: BeliefState) -> KernelResult:
        raise NotImplementedError  # Task 5

    def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]:
        raise NotImplementedError  # Task 5

    def advise_pruning(self, belief: BeliefState) -> set[str] | None:
        raise NotImplementedError  # Task 5

    def summarize(self, belief: BeliefState) -> dict[str, Any]:
        raise NotImplementedError  # Task 5
