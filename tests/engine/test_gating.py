from kym.engine.gating import PreconditionGating
from kym.model.attribute import Attribute
from kym.model.predicate import Predicate


def test_none_precondition_is_always_eligible() -> None:
    gating = PreconditionGating()
    attr = Attribute(id="color", value_space=["red", "blue"])
    assert gating.is_eligible(attr, {}) is True
    assert gating.is_eligible(attr, {"color": "red"}) is True


def test_predicate_precondition_satisfied_is_eligible() -> None:
    gating = PreconditionGating()
    attr = Attribute(
        id="spice",
        value_space=["mild", "hot"],
        precondition=Predicate([("category", {"food"})]),
    )
    assert gating.is_eligible(attr, {"category": "food"}) is True


def test_predicate_precondition_unsatisfied_is_ineligible() -> None:
    gating = PreconditionGating()
    attr = Attribute(
        id="spice",
        value_space=["mild", "hot"],
        precondition=Predicate([("category", {"food"})]),
    )
    assert gating.is_eligible(attr, {"category": "drink"}) is False
    assert gating.is_eligible(attr, {}) is False
