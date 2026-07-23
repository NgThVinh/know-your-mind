import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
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
