from kym.learning.ambiguity import AmbiguityDetector
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


def test_high_count_bimodal_cell_flagged_but_unobserved_is_not() -> None:
    store = InMemoryStore(
        objects=[Object(id="amb"), Object(id="plain")],
        attributes=[Attribute(id="a", value_space=["x", "y"])],
    )
    # Bimodal + high-count: confidence 10 >= 4, both means 0.5 >= 0.35 -> flagged.
    store.put_cell("amb", "a", Cell({"x": 5.0, "y": 5.0}, value_space=["x", "y"]))
    # "plain" has no materialized cell -> ignorance prior (unobserved) -> NOT flagged.

    flagged = AmbiguityDetector(store).detect("a")
    assert "amb" in flagged
    assert "plain" not in flagged
