from collections.abc import Iterable

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.model.prior import Prior
from kym.storage.base import KnowledgeStore


class InMemoryStore(KnowledgeStore):
    """Dict-backed KnowledgeStore. Schema is fixed at construction; only
    Cell data mutates afterward via put_cell/bulk_put.

    bulk_put is a raw restore (no provenance logging, no policy gating — that's
    Learner.seed's job). put_cell/get_cell alias the same Cell object by
    reference, so callers should not mutate a Cell in place after storing it.
    """

    def __init__(
        self,
        objects: Iterable[Object],
        attributes: Iterable[Attribute],
        priors: dict[str, Prior] | None = None,
    ) -> None:
        self._objects: dict[str, Object] = {o.id: o for o in objects}
        self._attributes: dict[str, Attribute] = {a.id: a for a in attributes}
        self._priors: dict[str, Prior] = dict(priors) if priors is not None else {}
        self._cells: dict[tuple[str, str], Cell] = {}

    def get_object(self, object_id: str) -> Object:
        return self._objects[object_id]

    def list_objects(self) -> Iterable[Object]:
        return list(self._objects.values())

    def get_attribute(self, attribute_id: str) -> Attribute:
        return self._attributes[attribute_id]

    def list_attributes(self) -> Iterable[Attribute]:
        return list(self._attributes.values())

    def get_cell(self, object_id: str, attribute_id: str) -> Cell:
        cell = self._cells.get((object_id, attribute_id))
        if cell is not None:
            return cell
        attribute = self._attributes[attribute_id]
        return Cell(value_space=attribute.value_space)

    def put_cell(self, object_id: str, attribute_id: str, cell: Cell) -> None:
        self._cells[(object_id, attribute_id)] = cell

    def cells_for_attribute(self, attribute_id: str) -> Iterable[tuple[str, Cell]]:
        return [
            (object_id, self.get_cell(object_id, attribute_id))
            for object_id in self._objects
        ]

    def get_priors(self) -> dict[str, Prior]:
        return dict(self._priors)

    def bulk_put(self, cells: Iterable[tuple[str, str, Cell]]) -> None:
        for object_id, attribute_id, cell in cells:
            self._cells[(object_id, attribute_id)] = cell
