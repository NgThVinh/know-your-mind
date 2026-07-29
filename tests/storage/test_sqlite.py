# tests/storage/test_sqlite.py
from pathlib import Path

import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import AttributeKind
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.model.prior import Prior
from kym.model.provenance import Provenance
from kym.storage.sqlite import SqliteStore

_VALUE_SPACE = ["yes", "no", "not_applicable"]


def _store(path: Path, priors: dict[str, Prior] | None = None) -> SqliteStore:
    objects = [Object(id="o1"), Object(id="o2", labels={"display": "Object 2"})]
    attributes = [
        Attribute(id="a1", value_space=_VALUE_SPACE),
        Attribute(
            id="a2",
            value_space=["yes", "no"],
            kind=AttributeKind.EXPERIENTIAL,
            precondition=Predicate(clauses=[("a1", {"yes", "no"})]),
            gamma=0.9,
        ),
    ]
    return SqliteStore(path / "store.db", objects=objects, attributes=attributes, priors=priors)


def test_get_object_returns_seeded_object(tmp_path: Path) -> None:
    store = _store(tmp_path)
    obj = store.get_object("o2")
    assert obj.id == "o2"
    assert obj.labels == {"display": "Object 2"}


def test_get_object_raises_key_error_for_unknown_id(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(KeyError):
        store.get_object("nope")


def test_list_objects_returns_everything_seeded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert {o.id for o in store.list_objects()} == {"o1", "o2"}


def test_get_attribute_round_trips_precondition_and_kind(tmp_path: Path) -> None:
    store = _store(tmp_path)
    attribute = store.get_attribute("a2")
    assert attribute.kind is AttributeKind.EXPERIENTIAL
    assert attribute.gamma == 0.9
    assert attribute.precondition == Predicate(clauses=[("a1", {"yes", "no"})])


def test_get_attribute_with_no_precondition_round_trips_none(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.get_attribute("a1").precondition is None


def test_get_attribute_raises_key_error_for_unknown_id(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(KeyError):
        store.get_attribute("nope")


def test_list_attributes_returns_everything_seeded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert {a.id for a in store.list_attributes()} == {"a1", "a2"}


def test_get_priors_returns_seeded_priors(tmp_path: Path) -> None:
    prior = Prior(object_id="o1", weight=2.0, strata={"region": "north"})
    store = _store(tmp_path, priors={"o1": prior})
    assert store.get_priors() == {"o1": prior}


def test_get_priors_defaults_to_empty_dict(tmp_path: Path) -> None:
    assert _store(tmp_path).get_priors() == {}


def test_get_cell_synthesizes_ignorance_prior_for_absent_cell(tmp_path: Path) -> None:
    store = _store(tmp_path)
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {}
    assert cell.value_space == _VALUE_SPACE
    assert cell.mean("yes") == pytest.approx(1 / 3)


def test_get_cell_returns_ignorance_prior_for_unknown_object_id(tmp_path: Path) -> None:
    assert _store(tmp_path).get_cell("nonexistent", "a1").counts == {}


def test_get_cell_raises_key_error_for_unknown_attribute(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(KeyError):
        store.get_cell("o1", "nope")


def test_put_cell_then_get_cell_round_trips_counts_and_provenance(tmp_path: Path) -> None:
    store = _store(tmp_path)
    cell = Cell(
        counts={"yes": 4.0, "no": 1.0},
        provenance=[Provenance(source="SEED:test", value="yes", weight=4.0, obs_id="obs-1")],
        value_space=_VALUE_SPACE,
    )
    store.put_cell("o1", "a1", cell)

    reloaded = store.get_cell("o1", "a1")
    assert reloaded.counts == {"yes": 4.0, "no": 1.0}
    assert reloaded.provenance == [
        Provenance(source="SEED:test", value="yes", weight=4.0, obs_id="obs-1")
    ]
    assert reloaded.value_space == _VALUE_SPACE


def test_cells_for_attribute_is_dense_over_all_objects(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.put_cell("o1", "a1", Cell(counts={"yes": 1.0}, value_space=_VALUE_SPACE))
    pairs = dict(store.cells_for_attribute("a1"))
    assert set(pairs) == {"o1", "o2"}
    assert pairs["o1"].counts == {"yes": 1.0}
    assert pairs["o2"].counts == {}  # ignorance prior, not absent


def test_bulk_put_materializes_many_cells(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.bulk_put(
        [
            ("o1", "a1", Cell(counts={"yes": 2.0}, value_space=_VALUE_SPACE)),
            ("o2", "a1", Cell(counts={"no": 3.0}, value_space=_VALUE_SPACE)),
        ]
    )
    assert store.get_cell("o1", "a1").counts == {"yes": 2.0}
    assert store.get_cell("o2", "a1").counts == {"no": 3.0}


def test_reopening_existing_file_without_schema_args_reads_persisted_schema(
    tmp_path: Path,
) -> None:
    _store(tmp_path).put_cell("o1", "a1", Cell(counts={"yes": 9.0}, value_space=_VALUE_SPACE))

    reopened = SqliteStore(tmp_path / "store.db")
    assert {o.id for o in reopened.list_objects()} == {"o1", "o2"}
    assert reopened.get_cell("o1", "a1").counts == {"yes": 9.0}
