import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.params import parameterize


def _store() -> InMemoryStore:
    objects = [Object(id="flu"), Object(id="dengue")]
    attributes = [
        Attribute(id="fever", value_space=["yes", "no"]),
        Attribute(id="unobserved_symptom", value_space=["yes", "no"]),
        Attribute(id="SEX", value_space=["M", "F"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    # Only "fever" is ever observed for "flu" -- 6 yes / 2 no -> mean("yes") = 7/10 = 0.7.
    store.put_cell("flu", "fever", Cell({"yes": 6.0, "no": 2.0}, value_space=["yes", "no"]))
    # "unobserved_symptom" and "SEX" are never put_cell'd -- both read back as the
    # ignorance prior (ungated confidence() == 0).
    return store


def test_parameterize_includes_only_observed_binary_edges() -> None:
    params = parameterize(
        _store(), {"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0}, config=NoisyORConfig()
    )

    assert params.q[("flu", "fever")] == pytest.approx(0.7)
    assert "flu" in params.parents["fever"]
    # dengue was never observed on fever -> not an edge, even though the attribute exists.
    assert ("dengue", "fever") not in params.q
    assert "dengue" not in params.parents.get("fever", frozenset())


def test_parameterize_excludes_unobserved_cells() -> None:
    params = parameterize(
        _store(), {"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0}, config=NoisyORConfig()
    )

    assert "unobserved_symptom" not in params.parents
    assert not any(attr == "unobserved_symptom" for (_disease, attr) in params.q)


def test_parameterize_excludes_non_binary_attributes() -> None:
    params = parameterize(
        _store(), {"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0}, config=NoisyORConfig()
    )

    # SEX has value_space ["M", "F"], not ["yes", "no"] -- excluded from the noisy-OR graph
    # even though it exists in the schema, per this plan's Global Constraints.
    assert "SEX" not in params.parents
    assert not any(attr == "SEX" for (_disease, attr) in params.q)


def test_parameterize_normalizes_priors_to_a_simplex() -> None:
    params = parameterize(
        _store(), {"flu", "dengue"}, priors={"flu": 3.0, "dengue": 1.0}, config=NoisyORConfig()
    )

    assert params.prior["flu"] == pytest.approx(0.75)
    assert params.prior["dengue"] == pytest.approx(0.25)
    assert sum(params.prior.values()) == pytest.approx(1.0)


def test_parameterize_floors_missing_prior() -> None:
    config = NoisyORConfig(prior_floor=1e-6)
    params = parameterize(_store(), {"flu", "dengue"}, priors={"flu": 1.0}, config=config)

    assert params.prior["dengue"] > 0.0
