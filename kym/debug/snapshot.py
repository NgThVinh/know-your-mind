"""Plain-dict serialization for model dataclasses.

No logic beyond field extraction -- shared by Debugger.explain_cell and (by
extension) explain_result's evidence trace, so both serialize a Cell the
same way. See architecture.md section 7.
"""

from typing import Any

from kym.model.cell import Cell
from kym.model.provenance import Provenance


def provenance_to_dict(provenance: Provenance) -> dict[str, Any]:
    return {
        "source": provenance.source,
        "value": provenance.value,
        "weight": provenance.weight,
        "obs_id": provenance.obs_id,
        "ts": provenance.ts,
    }


def cell_to_dict(cell: Cell) -> dict[str, Any]:
    return {
        "counts": dict(cell.counts),
        "mean": {v: cell.mean(v) for v in cell.value_space},
        "confidence": cell.confidence(),
        "state": cell.state().value,
        "provenance": [provenance_to_dict(p) for p in cell.provenance],
    }
