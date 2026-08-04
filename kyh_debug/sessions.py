"""In-memory session registry for the debug web server: one InferenceEngine
session per debug session, full undo history via a list of immutable
Session snapshots, and the combined state dict the API returns. One global
lock -- a local single-developer debug tool, not a concurrent service. See
docs/superpowers/specs/2026-07-23-kyh-debug-web-design.md."""

import threading
import uuid
from dataclasses import dataclass
from typing import Any, cast, get_args

from kyh_debug.gating_explain import explain_gating
from kyh_triage.context import DataSource, KernelChoice, SessionContext, build_context
from kym.debug.debugger import Debugger
from kym.engine.session import Session
from kym.model.enums import SessionMode

_RANKED_LIMIT = 10
_VALID_DATA: frozenset[str] = frozenset(get_args(DataSource))
_VALID_KERNELS: frozenset[str] = frozenset(get_args(KernelChoice))


@dataclass
class _SessionRecord:
    data: str
    kernel: str
    context: SessionContext
    debugger: Debugger
    history: list[Session]


class SessionManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, _SessionRecord] = {}

    def create(self, data: str, kernel: str) -> dict[str, Any]:
        if data not in _VALID_DATA:
            raise KeyError(data)
        if kernel not in _VALID_KERNELS:
            raise KeyError(kernel)
        ctx = build_context(cast(DataSource, data), cast(KernelChoice, kernel))
        session = ctx.engine.start_session(SessionMode.GUESS)
        debugger = Debugger(store=ctx.store, kernel=ctx.kernel, engine=ctx.engine)
        with self._lock:
            session_id = uuid.uuid4().hex
            self._records[session_id] = _SessionRecord(
                data=data, kernel=kernel, context=ctx, debugger=debugger, history=[session]
            )
        return self.state(session_id)

    def state(self, session_id: str) -> dict[str, Any]:
        return _build_state(session_id, self._records[session_id])

    def answer(self, session_id: str, attribute_id: str, answer: str) -> dict[str, Any]:
        record = self._records[session_id]
        with self._lock:
            current = record.history[-1]
            updated = record.context.engine.apply_answer(current, attribute_id, answer)
            record.history.append(updated)
        return _build_state(session_id, record)

    def undo(self, session_id: str) -> dict[str, Any]:
        record = self._records[session_id]
        with self._lock:
            if len(record.history) > 1:
                record.history.pop()
        return _build_state(session_id, record)

    def candidate_cells(self, session_id: str, object_id: str) -> dict[str, Any]:
        record = self._records[session_id]
        session = record.history[-1]
        return {
            "object_id": object_id,
            "cells": {
                attribute_id: record.debugger.explain_cell(object_id, attribute_id)
                for attribute_id in session.answers
            },
        }


def _build_state(session_id: str, record: _SessionRecord) -> dict[str, Any]:
    ctx = record.context
    engine = ctx.engine
    session = record.history[-1]

    stopped, stop_reason = engine.should_stop(session)
    result = engine.result(session)
    chosen = None if stopped else engine.select_question(session)

    eligible_ranking = record.debugger.explain_question_choice(session)

    ineligible: list[dict[str, Any]] = []
    for attribute in ctx.store.list_attributes():
        if attribute.id in session.asked:
            continue
        reasons = explain_gating(attribute, session.answers)
        if not reasons:
            continue
        ineligible.append(
            {
                "attribute_id": attribute.id,
                "prompt": ctx.prompts.get(attribute.id, attribute.id),
                "reasons": [
                    {"attribute_id": u.attribute_id, "expected": u.expected, "actual": u.actual}
                    for u in reasons
                ],
            }
        )

    return {
        "session_id": session_id,
        "data": record.data,
        "kernel": record.kernel,
        "answers": dict(session.answers),
        "asked": sorted(session.asked),
        "stopped": stopped,
        "stop_reason": stop_reason,
        "can_undo": len(record.history) > 1,
        "ranked": [
            {
                "object_id": c.object_id,
                "name": ctx.names.get(c.object_id, c.object_id),
                "score": c.score,
            }
            for c in result.ranked[:_RANKED_LIMIT]
        ],
        "is_normalized": result.is_normalized,
        "next_question": None
        if chosen is None
        else {
            "attribute_id": chosen.id,
            "prompt": ctx.prompts.get(chosen.id, chosen.id),
            "value_space": list(chosen.value_space),
        },
        "eligible_ranking": [
            {
                "attribute_id": entry["attribute_id"],
                "prompt": ctx.prompts.get(entry["attribute_id"], entry["attribute_id"]),
                "information_gain": entry["information_gain"],
                "chosen": chosen is not None and entry["attribute_id"] == chosen.id,
            }
            for entry in eligible_ranking
        ],
        "ineligible": ineligible,
    }
