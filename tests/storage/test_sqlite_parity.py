# tests/storage/test_sqlite_parity.py
from pathlib import Path

import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.storage.base import KnowledgeStore
from kym.storage.memory import InMemoryStore
from kym.storage.sqlite import SqliteStore

_VALUE_SPACE = ["yes", "no"]


def _objects_and_attributes() -> tuple[list[Object], list[Attribute]]:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [
        Attribute(id="a1", value_space=_VALUE_SPACE),
        Attribute(
            id="a2",
            value_space=_VALUE_SPACE,
            precondition=Predicate(clauses=[("a1", {"yes"})]),
        ),
    ]
    return objects, attributes


def _stores(tmp_path: Path) -> list[KnowledgeStore]:
    objects, attributes = _objects_and_attributes()
    memory = InMemoryStore(objects=objects, attributes=attributes)
    objects, attributes = _objects_and_attributes()  # fresh instances, no shared mutation
    sqlite = SqliteStore(tmp_path / "parity.db", objects=objects, attributes=attributes)
    return [memory, sqlite]


@pytest.mark.parametrize("store_index", [0, 1])
def test_same_operation_sequence_yields_same_results(store_index: int, tmp_path: Path) -> None:
    store = _stores(tmp_path)[store_index]

    assert {o.id for o in store.list_objects()} == {"o1", "o2"}
    assert {a.id for a in store.list_attributes()} == {"a1", "a2"}
    assert store.get_attribute("a2").precondition == Predicate(clauses=[("a1", {"yes"})])
    assert store.get_cell("o1", "a1").counts == {}
    assert store.get_cell("o1", "a1").mean("yes") == pytest.approx(0.5)

    store.put_cell("o1", "a1", Cell(counts={"yes": 3.0, "no": 1.0}, value_space=_VALUE_SPACE))
    assert store.get_cell("o1", "a1").counts == {"yes": 3.0, "no": 1.0}

    store.bulk_put([("o2", "a1", Cell(counts={"no": 2.0}, value_space=_VALUE_SPACE))])
    pairs = dict(store.cells_for_attribute("a1"))
    assert pairs["o1"].counts == {"yes": 3.0, "no": 1.0}
    assert pairs["o2"].counts == {"no": 2.0}

    with pytest.raises(KeyError):
        store.get_object("nope")
    with pytest.raises(KeyError):
        store.get_attribute("nope")
    with pytest.raises(KeyError):
        store.get_cell("o1", "nope")
