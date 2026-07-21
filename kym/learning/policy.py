from dataclasses import dataclass, field

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import AttributeKind


@dataclass
class LearningPolicy:
    """Gates who may write to a cell. Ships empty; domains (Phase 2) configure
    locked_sources/gameplay_writable_kinds (e.g. a medical clinical-cell lock).
    See architecture.md section 6.
    """

    locked_sources: set[str] = field(default_factory=set)
    gameplay_writable_kinds: set[AttributeKind] | None = None

    def may_write(self, cell: Cell, attribute: Attribute, source: str) -> bool:
        is_privileged = source in self.locked_sources
        if not is_privileged:
            cell_is_locked = any(p.source in self.locked_sources for p in cell.provenance)
            if cell_is_locked:
                return False
            if (
                self.gameplay_writable_kinds is not None
                and attribute.kind not in self.gameplay_writable_kinds
            ):
                return False
        return True
