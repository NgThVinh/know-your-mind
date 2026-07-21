"""Debugger: turns opaque engine/kernel/store state into plain, serializable
dicts. Structured data only -- no rendering, no I/O (CLAUDE.md). Never reads
inside a BeliefState (invariant 1): belief-derived data comes only through
kernel.summarize/information_gain and engine.result, always called with
session.belief passed through as an opaque argument. See architecture.md
section 7.
"""

from typing import Any

from kym.debug.snapshot import cell_to_dict
from kym.engine.inference import InferenceEngine
from kym.engine.session import Session
from kym.kernel.base import InferenceKernel
from kym.storage.base import KnowledgeStore


class Debugger:
    def __init__(
        self,
        store: KnowledgeStore,
        kernel: InferenceKernel,
        engine: InferenceEngine,
    ) -> None:
        self._store = store
        self._kernel = kernel
        self._engine = engine

    def explain_cell(self, object_id: str, attribute_id: str) -> dict[str, Any]:
        cell = self._store.get_cell(object_id, attribute_id)
        return {
            "object_id": object_id,
            "attribute_id": attribute_id,
            **cell_to_dict(cell),
        }

    def explain_question_choice(self, session: Session) -> list[dict[str, Any]]:
        entries = [
            {
                "attribute_id": attr.id,
                "information_gain": self._kernel.information_gain(attr.id, session.belief),
            }
            for attr in self._engine.eligible_attributes(session)
        ]
        return sorted(entries, key=lambda e: e["information_gain"], reverse=True)
