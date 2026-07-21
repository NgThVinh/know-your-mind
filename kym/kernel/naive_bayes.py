import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from kym.config import NaiveBayesConfig
from kym.kernel.base import BeliefState, Candidate, InferenceKernel, KernelResult
from kym.kernel.likelihood import LikelihoodModel
from kym.storage.base import KnowledgeStore


@dataclass
class NaiveBayesBelief(BeliefState):
    """Concrete BeliefState for NaiveBayesKernel: object_id -> normalized belief."""

    scores: dict[str, float] = field(default_factory=dict)


class NaiveBayesKernel(InferenceKernel):
    """The default in-core kernel. Reads cell.mean(value) directly -- no
    parameterize()/KernelParams. See architecture.md section 4.1.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        likelihood: LikelihoodModel,
        config: NaiveBayesConfig,
    ) -> None:
        self._store = store
        self._likelihood = likelihood
        self._config = config

    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState:
        floored = {
            o: max(priors.get(o, 0.0), self._config.prior_floor) for o in candidates
        }
        total = sum(floored.values())
        return NaiveBayesBelief({o: v / total for o, v in floored.items()})

    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        attribute = self._store.get_attribute(attribute_id)
        raw: dict[str, float] = {}
        for object_id, prior_score in belief.scores.items():
            cell = self._store.get_cell(object_id, attribute_id)
            evidence = sum(
                cell.mean(v) * self._likelihood.likelihood(v, answer)
                for v in attribute.value_space
            )
            raw[object_id] = prior_score * evidence
        total = sum(raw.values())
        return NaiveBayesBelief({o: v / total for o, v in raw.items()})

    def information_gain(self, attribute_id: str, belief: BeliefState) -> float:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        attribute = self._store.get_attribute(attribute_id)
        cells = {o: self._store.get_cell(o, attribute_id) for o in belief.scores}
        prior_entropy = _entropy(belief.scores.values())
        expected_conditional = 0.0
        for value in attribute.value_space:
            joint = {o: belief.scores[o] * cells[o].mean(value) for o in belief.scores}
            p_value = sum(joint.values())
            if p_value <= 0.0:
                continue
            conditional = [s / p_value for s in joint.values()]
            expected_conditional += p_value * _entropy(conditional)
        return prior_entropy - expected_conditional

    def result(self, belief: BeliefState) -> KernelResult:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        ranked = sorted(
            (Candidate(object_id=o, score=s) for o, s in belief.scores.items()),
            key=lambda c: c.score,
            reverse=True,
        )
        return KernelResult(ranked=ranked, is_normalized=True, meta={})

    def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        top = max(belief.scores.values())
        if top > self._config.confidence_threshold:
            return True, "confident"
        return False, ""

    def advise_pruning(self, belief: BeliefState) -> set[str] | None:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        top = max(belief.scores.values())
        floor = self._config.prune_floor * top
        return {o for o, s in belief.scores.items() if s >= floor}

    def summarize(self, belief: BeliefState) -> dict[str, Any]:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        ranked = sorted(belief.scores.items(), key=lambda kv: kv[1], reverse=True)
        return {"ranked": ranked, "top": ranked[0]}


def _entropy(probabilities: Iterable[float]) -> float:
    return -sum(p * math.log2(p) for p in probabilities if p > 0.0)
