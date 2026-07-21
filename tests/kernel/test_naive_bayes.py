import math

import pytest

from kym.config import NaiveBayesConfig
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


def _kernel(store: InMemoryStore, config: NaiveBayesConfig | None = None) -> NaiveBayesKernel:
    return NaiveBayesKernel(
        store=store, likelihood=SoftLikelihood(), config=config or NaiveBayesConfig()
    )


def _two_object_store() -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [
        Attribute(id="splits", value_space=["yes", "no"]),
        Attribute(id="uniform", value_space=["yes", "no"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    store.put_cell("o1", "splits", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"]))
    store.put_cell("o2", "splits", Cell({"yes": 1.0, "no": 9.0}, value_space=["yes", "no"]))
    # "uniform" doesn't discriminate: both objects look the same on it.
    store.put_cell("o1", "uniform", Cell({"yes": 5.0, "no": 5.0}, value_space=["yes", "no"]))
    store.put_cell("o2", "uniform", Cell({"yes": 5.0, "no": 5.0}, value_space=["yes", "no"]))
    return store


def test_init_belief_normalizes_given_priors() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 3.0, "o2": 1.0})
    result = kernel.result(belief)
    scores = {c.object_id: c.score for c in result.ranked}
    assert scores["o1"] == pytest.approx(0.75)
    assert scores["o2"] == pytest.approx(0.25)


def test_init_belief_floors_missing_or_zero_prior() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0})  # o2 missing
    result = kernel.result(belief)
    scores = {c.object_id: c.score for c in result.ranked}
    assert scores["o2"] > 0.0

    belief_neg = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": -5.0})
    scores_neg = {c.object_id: c.score for c in kernel.result(belief_neg).ranked}
    assert scores_neg["o2"] > 0.0


def test_update_returns_new_belief_and_does_not_mutate_input() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    before = {c.object_id: c.score for c in kernel.result(belief).ranked}
    updated = kernel.update(belief, "splits", "yes")
    assert updated is not belief
    after_original = {c.object_id: c.score for c in kernel.result(belief).ranked}
    assert after_original == before  # input belief unchanged


def test_update_favors_object_matching_answer() -> None:
    # Hand-computed: alpha=1, match=0.85, mismatch=0.15, uniform 50/50 prior, answer="yes"
    # mean_o1(yes)=(9+1)/(10+2)=10/12; evidence_o1=(10/12)*0.85+(2/12)*0.15=8.80/12
    # mean_o2(yes)=(1+1)/12=2/12;  evidence_o2=(2/12)*0.85+(10/12)*0.15=3.20/12
    # normalized: o1=8.80/12.00=0.73333, o2=3.20/12.00=0.26667
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    updated = kernel.update(belief, "splits", "yes")
    scores = {c.object_id: c.score for c in kernel.result(updated).ranked}
    assert scores["o1"] == pytest.approx(0.733333, abs=1e-5)
    assert scores["o2"] == pytest.approx(0.266667, abs=1e-5)


def test_update_never_produces_exact_zero_and_allows_recovery() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    driven_low = kernel.update(belief, "splits", "yes")
    scores_low = {c.object_id: c.score for c in kernel.result(driven_low).ranked}
    assert scores_low["o2"] > 0.0
    recovered = kernel.update(driven_low, "splits", "no")
    scores_recovered = {c.object_id: c.score for c in kernel.result(recovered).ranked}
    assert scores_recovered["o2"] > scores_low["o2"]


def test_update_unknown_answer_is_a_no_op() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 3.0, "o2": 1.0})
    before = {c.object_id: c.score for c in kernel.result(belief).ranked}
    updated = kernel.update(belief, "splits", "unknown")
    after = {c.object_id: c.score for c in kernel.result(updated).ranked}
    assert after["o1"] == pytest.approx(before["o1"])
    assert after["o2"] == pytest.approx(before["o2"])


def test_information_gain_prefers_discriminating_attribute() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    ig_splits = kernel.information_gain("splits", belief)
    ig_uniform = kernel.information_gain("uniform", belief)
    assert ig_splits > ig_uniform
    assert ig_uniform == pytest.approx(0.0, abs=1e-9)


def test_information_gain_is_invariant_to_likelihood_hedge_constants() -> None:
    class DifferentHedgeLikelihood(SoftLikelihood):
        def likelihood(self, stored_value: str, answer: str) -> float:
            if answer in ("probably_yes", "probably_no"):
                return 0.99  # deliberately different from SoftLikelihood's hedges
            return super().likelihood(stored_value, answer)

    store = _two_object_store()
    kernel_a = _kernel(store)
    kernel_b = NaiveBayesKernel(
        store=store, likelihood=DifferentHedgeLikelihood(), config=NaiveBayesConfig()
    )
    belief = kernel_a.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    assert kernel_a.information_gain("splits", belief) == pytest.approx(
        kernel_b.information_gain("splits", belief)
    )


def test_is_conclusive_above_and_below_threshold() -> None:
    kernel = _kernel(_two_object_store(), NaiveBayesConfig(confidence_threshold=0.9))
    confident_belief = kernel.init_belief({"o1", "o2"}, {"o1": 99.0, "o2": 1.0})
    ok, why = kernel.is_conclusive(confident_belief)
    assert ok is True
    assert why == "confident"

    unsure_belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    ok2, why2 = kernel.is_conclusive(unsure_belief)
    assert ok2 is False
    assert why2 == ""


def test_advise_pruning_keeps_objects_above_floor_and_never_returns_none() -> None:
    kernel = _kernel(_two_object_store(), NaiveBayesConfig(prune_floor=0.5))
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 99.0, "o2": 1.0})
    live = kernel.advise_pruning(belief)
    assert live is not None
    assert "o1" in live
    before = {c.object_id: c.score for c in kernel.result(belief).ranked}
    kernel.advise_pruning(belief)  # calling again must not mutate
    after = {c.object_id: c.score for c in kernel.result(belief).ranked}
    assert after == before


def test_summarize_shape() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 3.0, "o2": 1.0})
    summary = kernel.summarize(belief)
    assert set(summary.keys()) == {"ranked", "top"}
    assert summary["top"][0] == "o1"


def test_result_is_sorted_descending_and_normalized() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 3.0})
    result = kernel.result(belief)
    assert result.is_normalized is True
    assert result.ranked[0].object_id == "o2"
    assert result.ranked[0].score > result.ranked[1].score
    assert math.isclose(sum(c.score for c in result.ranked), 1.0)


def test_update_with_unmaterialized_cell_does_not_hard_eliminate() -> None:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [Attribute(id="sparse", value_space=["yes", "no"])]
    store = InMemoryStore(objects=objects, attributes=attributes)
    store.put_cell("o1", "sparse", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"]))
    # o2 has NO materialized cell for "sparse" -- this is the exact scenario
    # that hard-eliminated candidates before Cell.mean was Dirichlet-smoothed.
    kernel = _kernel(store)
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    updated = kernel.update(belief, "sparse", "yes")
    scores = {c.object_id: c.score for c in kernel.result(updated).ranked}
    assert scores["o1"] > 0.0
    assert scores["o2"] > 0.0
