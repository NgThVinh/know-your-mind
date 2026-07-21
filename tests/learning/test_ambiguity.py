from kym.learning.ambiguity import AmbiguityDetector
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


def _store_with_cells(cells: dict[str, Cell]) -> InMemoryStore:
    objects = [Object(id=oid) for oid in cells]
    attributes = [Attribute(id="a1", value_space=["yes", "no"])]
    store = InMemoryStore(objects=objects, attributes=attributes)
    for object_id, cell in cells.items():
        store.put_cell(object_id, "a1", cell)
    return store


def test_detect_flags_high_confidence_bimodal_cell() -> None:
    # counts {"yes": 4, "no": 4}, N=8, alpha=1, |V|=2 -> mean(yes)=mean(no)=5/10=0.5
    # confidence()=8 >= 4.0 floor; both means >= 0.35 threshold -> ambiguous.
    store = _store_with_cells(
        {"o1": Cell({"yes": 4.0, "no": 4.0}, value_space=["yes", "no"])}
    )
    detector = AmbiguityDetector(store)
    assert detector.detect("a1") == ["o1"]


def test_detect_does_not_flag_converged_cell() -> None:
    # counts {"yes": 20, "no": 0}, N=20 -> mean(yes)=21/22~0.955, mean(no)=1/22~0.045
    # only one value crosses the threshold -> not ambiguous.
    store = _store_with_cells(
        {"o1": Cell({"yes": 20.0, "no": 0.0}, value_space=["yes", "no"])}
    )
    detector = AmbiguityDetector(store)
    assert detector.detect("a1") == []


def test_detect_does_not_flag_low_confidence_cell() -> None:
    # counts {"yes": 1, "no": 1}, N=2 < 4.0 floor -> not enough evidence to trust the shape.
    store = _store_with_cells(
        {"o1": Cell({"yes": 1.0, "no": 1.0}, value_space=["yes", "no"])}
    )
    detector = AmbiguityDetector(store)
    assert detector.detect("a1") == []
