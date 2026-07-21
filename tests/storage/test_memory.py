import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import CellState
from kym.model.object import Object
from kym.model.prior import Prior
from kym.model.provenance import Provenance
from kym.storage.memory import InMemoryStore

_VALUE_SPACE = ["yes", "no", "not_applicable"]


def _store(priors: dict[str, Prior] | None = None) -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [Attribute(id="a1", value_space=_VALUE_SPACE)]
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


def test_get_cell_absent_returns_ignorance_prior_never_raises() -> None:
    store = _store()
    cell = store.get_cell("o1", "a1")
    assert cell.confidence() == 0.0
    assert cell.state() is CellState.UNOBSERVED


def test_get_cell_absent_binds_value_space_from_attribute() -> None:
    store = _store()
    cell = store.get_cell("o1", "a1")
    assert cell.value_space == _VALUE_SPACE
    assert cell.mean("yes") == 1 / 3  # uniform, not zero


def test_get_cell_raises_key_error_for_unknown_attribute_id() -> None:
    store = _store()
    with pytest.raises(KeyError):
        store.get_cell("o1", "nope")


def test_put_cell_then_get_cell_round_trips_counts_and_provenance() -> None:
    store = _store()
    prov = Provenance(source="seed", value="yes", weight=3.0)
    original = Cell(counts={"yes": 3.0}, provenance=[prov], value_space=_VALUE_SPACE)
    store.put_cell("o1", "a1", original)
    retrieved = store.get_cell("o1", "a1")
    assert retrieved.counts == {"yes": 3.0}
    assert retrieved.provenance == [prov]


def test_put_cell_overwrites_not_merges() -> None:
    store = _store()
    store.put_cell("o1", "a1", Cell(counts={"yes": 1.0}, value_space=_VALUE_SPACE))
    store.put_cell("o1", "a1", Cell(counts={"no": 5.0}, value_space=_VALUE_SPACE))
    assert store.get_cell("o1", "a1").counts == {"no": 5.0}


def test_get_cell_is_scoped_per_object_and_attribute() -> None:
    store = _store()
    store.put_cell("o1", "a1", Cell(counts={"yes": 1.0}, value_space=_VALUE_SPACE))
    assert store.get_cell("o2", "a1").confidence() == 0.0


def test_cells_for_attribute_yields_one_entry_per_object() -> None:
    store = _store()
    pairs = list(store.cells_for_attribute("a1"))
    assert {object_id for object_id, _ in pairs} == {"o1", "o2"}


def test_cells_for_attribute_uses_ignorance_prior_for_unmaterialized_objects() -> None:
    store = _store()
    store.put_cell("o1", "a1", Cell(counts={"yes": 4.0}, value_space=_VALUE_SPACE))
    pairs = dict(store.cells_for_attribute("a1"))
    assert pairs["o1"].confidence() == 4.0
    assert pairs["o2"].confidence() == 0.0
    assert pairs["o2"].state() is CellState.UNOBSERVED


def test_bulk_put_materializes_multiple_cells() -> None:
    store = _store()
    store.bulk_put(
        [
            ("o1", "a1", Cell(counts={"yes": 2.0}, value_space=_VALUE_SPACE)),
            ("o2", "a1", Cell(counts={"no": 1.0}, value_space=_VALUE_SPACE)),
        ]
    )
    assert store.get_cell("o1", "a1").counts == {"yes": 2.0}
    assert store.get_cell("o2", "a1").counts == {"no": 1.0}


def test_bulk_put_is_not_the_dataset_ingestion_path() -> None:
    # bulk_put is a raw restore: it does not append provenance or apply any
    # policy gate. A Cell with no provenance round-trips with none.
    store = _store()
    store.bulk_put([("o1", "a1", Cell(counts={"yes": 1.0}, value_space=_VALUE_SPACE))])
    assert store.get_cell("o1", "a1").provenance == []
