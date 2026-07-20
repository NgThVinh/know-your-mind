import pytest

from kym.model.attribute import Attribute
from kym.model.object import Object
from kym.model.prior import Prior
from kym.storage.memory import InMemoryStore


def _store(priors: dict[str, Prior] | None = None) -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [Attribute(id="a1", value_space=["yes", "no", "not_applicable"])]
    return InMemoryStore(objects=objects, attributes=attributes, priors=priors)


def test_get_object_returns_seeded_object() -> None:
    store = _store()
    assert store.get_object("o1").id == "o1"


def test_get_object_raises_key_error_for_unknown_id() -> None:
    store = _store()
    with pytest.raises(KeyError):
        store.get_object("nope")


def test_list_objects_returns_everything_seeded() -> None:
    store = _store()
    assert {o.id for o in store.list_objects()} == {"o1", "o2"}


def test_get_attribute_returns_seeded_attribute() -> None:
    store = _store()
    assert store.get_attribute("a1").id == "a1"


def test_get_attribute_raises_key_error_for_unknown_id() -> None:
    store = _store()
    with pytest.raises(KeyError):
        store.get_attribute("nope")


def test_list_attributes_returns_everything_seeded() -> None:
    store = _store()
    assert {a.id for a in store.list_attributes()} == {"a1"}


def test_get_priors_returns_seeded_priors() -> None:
    prior = Prior(object_id="o1", weight=2.0)
    store = _store(priors={"o1": prior})
    assert store.get_priors() == {"o1": prior}


def test_get_priors_defaults_to_empty_dict() -> None:
    store = _store()
    assert store.get_priors() == {}
