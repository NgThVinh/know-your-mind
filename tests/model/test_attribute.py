from kym.model.attribute import Attribute
from kym.model.enums import AttributeKind
from kym.model.predicate import AnswerEquals


def test_attribute_defaults() -> None:
    a = Attribute(id="color", value_space=["red", "blue", "not_applicable"])
    assert a.id == "color"
    assert a.value_space == ["red", "blue", "not_applicable"]
    assert a.kind is AttributeKind.OBJECTIVE
    assert a.precondition is None
    assert a.gamma == 1.0


def test_attribute_carries_precondition() -> None:
    pre = AnswerEquals("category", "food")
    a = Attribute(
        id="flavor",
        value_space=["sweet", "not_applicable"],
        precondition=pre,
    )
    assert a.precondition is pre
