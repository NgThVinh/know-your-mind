import pytest

from kym.config import EngineConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore
from kym_kernels.noisy_or.belief import NoisyORBelief
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.kernel import NoisyORKernel


def _toy_store() -> InMemoryStore:
    """flu and dengue both cause fever (6 yes / 2 no -> mean=0.7); only flu causes
    runny_nose (7 yes / 1 no -> mean=0.8). Equal prior weights (default 1.0) ->
    normalized prior 0.5/0.5 for each disease."""
    objects = [Object(id="flu"), Object(id="dengue")]
    attributes = [
        Attribute(id="fever", value_space=["yes", "no"]),
        Attribute(id="runny_nose", value_space=["yes", "no"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    store.put_cell("flu", "fever", Cell({"yes": 6.0, "no": 2.0}, value_space=["yes", "no"]))
    store.put_cell("dengue", "fever", Cell({"yes": 6.0, "no": 2.0}, value_space=["yes", "no"]))
    store.put_cell("flu", "runny_nose", Cell({"yes": 7.0, "no": 1.0}, value_space=["yes", "no"]))
    return store


def _kernel(store: InMemoryStore) -> NoisyORKernel:
    config = NoisyORConfig(default_leak=0.05, leak_overrides={"runny_nose": 0.02})
    return NoisyORKernel(store=store, config=config)


def test_init_belief_starts_at_normalized_prior() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    assert isinstance(belief, NoisyORBelief)

    assert belief.marginals["flu"] == pytest.approx(0.5)
    assert belief.marginals["dengue"] == pytest.approx(0.5)


def test_update_unknown_answer_is_a_no_op() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    assert isinstance(belief, NoisyORBelief)

    updated = kernel.update(belief, "fever", "unknown")
    assert isinstance(updated, NoisyORBelief)

    assert updated.marginals == belief.marginals
    assert updated.evidence_pos == frozenset()


def test_update_yes_raises_connected_diseases() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    assert isinstance(belief, NoisyORBelief)

    updated = kernel.update(belief, "fever", "yes")
    assert isinstance(updated, NoisyORBelief)

    assert updated.marginals["flu"] == pytest.approx(0.552524, abs=1e-4)
    assert updated.marginals["dengue"] == pytest.approx(0.552524, abs=1e-4)
    assert updated.evidence_pos == frozenset({"fever"})


def test_update_explaining_away_end_to_end() -> None:
    """The acid test, wired through the real kernel + a real store this time
    (Task 2 proved the pure math; this proves parameterize+kernel wiring)."""
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    assert isinstance(belief, NoisyORBelief)

    after_fever = kernel.update(belief, "fever", "yes")
    assert isinstance(after_fever, NoisyORBelief)
    after_both = kernel.update(after_fever, "runny_nose", "yes")
    assert isinstance(after_both, NoisyORBelief)

    assert after_both.marginals["flu"] > after_fever.marginals["flu"]
    assert after_both.marginals["dengue"] < after_fever.marginals["dengue"]
    assert after_both.marginals["dengue"] == pytest.approx(0.547097, abs=1e-4)


def test_information_gain_prefers_the_more_informative_symptom() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    belief = kernel.update(belief, "fever", "yes")

    ig = kernel.information_gain("runny_nose", belief)

    assert ig > 0.0


def test_information_gain_of_already_asked_attribute_is_zero() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    belief = kernel.update(belief, "fever", "yes")

    assert kernel.information_gain("fever", belief) == 0.0


def test_update_non_binary_answer_is_a_no_op() -> None:
    """A non-yes/no token (e.g. a demographic like SEX's "M"/"F") isn't modeled by this
    kernel's causal graph -- contributes no evidence, same as "unknown"."""
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    assert isinstance(belief, NoisyORBelief)

    updated = kernel.update(belief, "fever", "M")
    assert isinstance(updated, NoisyORBelief)

    assert updated.marginals == belief.marginals


def test_result_is_not_normalized_and_ranked_by_marginal() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    belief = kernel.update(belief, "fever", "yes")
    belief = kernel.update(belief, "runny_nose", "yes")

    result = kernel.result(belief)

    assert result.is_normalized is False
    assert result.ranked[0].object_id == "flu"  # higher marginal after explaining-away
    assert result.ranked[0].score > result.ranked[1].score


def test_is_conclusive_false_when_no_evidence_yet() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})

    conclusive, _why = kernel.is_conclusive(belief)

    assert conclusive is False


def _many_diseases_store(n: int = 20) -> InMemoryStore:
    """Regression fixture for a real bug found via manual --noisy-or testing on
    the real ~49-disease DDXPlus store: near-uniform priors over many candidates
    made narrow_count trivially small after just ONE answer (the answered
    symptom's connected diseases drop; the rest sit unchanged, already below
    significance_threshold), so is_conclusive stopped the session after one
    question. n diseases, one symptom shared by most of them."""
    objects = [Object(id=f"d{i}") for i in range(n)]
    shared_parents = [f"d{i}" for i in range(n - 2)]  # all but the last two share "shared"
    attributes = [Attribute(id="shared", value_space=["yes", "no"])]
    store = InMemoryStore(objects=objects, attributes=attributes)
    for disease_id in shared_parents:
        store.put_cell(
            disease_id, "shared", Cell({"yes": 7.0, "no": 1.0}, value_space=["yes", "no"])
        )
    return store


def test_is_conclusive_does_not_stop_after_a_single_answer_at_scale() -> None:
    kernel = NoisyORKernel(store=_many_diseases_store(), config=NoisyORConfig())
    candidates = {f"d{i}" for i in range(20)}
    belief = kernel.init_belief(candidates, priors=dict.fromkeys(candidates, 1.0))

    belief = kernel.update(belief, "shared", "no")
    conclusive, _why = kernel.is_conclusive(belief)

    assert conclusive is False


def test_advise_pruning_never_drops_a_disease_above_hard_floor() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    belief = kernel.update(belief, "fever", "yes")
    belief = kernel.update(belief, "runny_nose", "yes")

    live = kernel.advise_pruning(belief)

    assert live is not None
    assert "flu" in live
    assert "dengue" in live  # low marginal, but still above prune_hard_floor -- never eliminated


def test_summarize_exposes_marginals_as_a_plain_dict() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})

    summary = kernel.summarize(belief)

    assert summary["marginals"]["flu"] == pytest.approx(0.5)
    assert summary["top"][0] in ("flu", "dengue")


def test_full_session_runs_end_to_end_with_the_engine() -> None:
    kernel = _kernel(_toy_store())
    engine = InferenceEngine(
        store=_toy_store(),
        kernel=kernel,
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=None),
    )

    session = engine.start_session(SessionMode.GUESS)
    for _ in range(5):
        stop, _why = engine.should_stop(session)
        if stop:
            break
        attr = engine.select_question(session)
        if attr is None:
            break
        session = engine.apply_answer(session, attr.id, "yes")

    result = engine.result(session)
    assert result.is_normalized is False
    assert len(result.ranked) == 2
