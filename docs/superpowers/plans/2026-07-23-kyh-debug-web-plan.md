# KYH Debug Web Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local, live, stdlib-only debug web UI over `kyh_triage` sessions that visualizes belief state, question-selection reasoning, gating explanations, and evidence drill-down at every step.

**Architecture:** Extract `kyh_triage`'s store/kernel/engine construction into a reusable `kyh_triage/context.py`; build a new `kyh_debug/` app package with a pure `gating_explain.py`, an in-memory `SessionManager`, a stdlib `http.server`-based JSON API, and a vanilla-JS static frontend.

**Tech Stack:** Python 3.12 stdlib only (`http.server`, `json`, `threading`, `uuid`, `webbrowser`); vanilla HTML/CSS/JS frontend, no build step, no CDN.

**Spec deviation found during planning:** the spec's `SessionContext` had only `(store, engine, names, prompts)`. Task 3's `SessionManager` needs to construct `kym.debug.Debugger(store, kernel, engine)`, which requires the kernel object directly — `InferenceEngine` keeps its kernel private by design (invariant: the engine encapsulates kernel selection), so there is no way to recover it from `engine` alone. `SessionContext` therefore gains a `kernel: InferenceKernel` field. This is documented here and will be patched into the committed spec doc as a one-line addendum after this plan is written; it does not change the design's intent, only completes a shape gap the spec itself couldn't fully see without this build-out.

## Global Constraints

- `kym/` is frozen — no task in this plan touches any file under `kym/`. (CLAUDE.md)
- No new runtime dependency: `kyh_debug` uses only Python 3.12 stdlib + the project's existing `kym`/`kym_kernels`/`kyh_triage` packages. (spec: Architecture)
- Apps may import `kym`, `kym_kernels`, and other apps freely — no new dependency-guard test is needed for `kyh_debug` (only `kym_kernels/` has a restricted import set, already enforced by existing tests). `kyh_triage`'s existing `tests/kyh_triage/test_dependency.py` already allows `kym_kernels` — unaffected by this plan. (spec: Testing)
- `BeliefState` is never read directly anywhere in this plan's new code — only via `kernel.summarize`/`information_gain`/`result`/`Debugger`, exactly as existing code already does. (CLAUDE.md invariant 1)
- Every count/provenance path is read-only in this plan (no new writes to any `Cell`) — invariant 6 (provenance-on-write) is not implicated.
- `ruff check` and `ty check` must be clean (project-wide) after every task; `pytest` must be fully green after every task. (CLAUDE.md Definition of Done)
- Binds to `127.0.0.1` only; no auth. This is a local single-developer debug tool. (spec: Error handling)

---

## File Structure

- **Modify** `kyh_triage/triage.py` — extract `build_kernel(store)` out of `build_engine(store)`.
- **Create** `kyh_triage/context.py` — `SessionContext` + `build_context(mode)`.
- **Modify** `kyh_triage/cli.py` — use `context.build_context` instead of inlining store/engine construction.
- **Create** `kyh_debug/__init__.py` — empty, marks the package (avoids ruff INP001).
- **Create** `kyh_debug/gating_explain.py` — `UnmetClause` + `explain_gating`.
- **Create** `kyh_debug/sessions.py` — `SessionManager`.
- **Create** `kyh_debug/server.py` — `DebugRequestHandler` + `main()`.
- **Create** `kyh_debug/static/index.html`, `kyh_debug/static/style.css`, `kyh_debug/static/app.js`.
- **Modify** `pyproject.toml` — add the `kyh-debug` console script entry and a `T201` per-file-ignore for `kyh_debug/server.py`.
- **Create** `tests/kyh_triage/test_context.py`, **Modify** `tests/kyh_triage/test_triage.py`.
- **Create** `tests/kyh_debug/test_gating_explain.py`, `tests/kyh_debug/test_sessions.py`, `tests/kyh_debug/test_server.py`.

---

### Task 1: Extract `kyh_triage/context.py` (store/kernel/engine construction)

**Files:**
- Modify: `kyh_triage/triage.py`
- Modify: `tests/kyh_triage/test_triage.py`
- Create: `kyh_triage/context.py`
- Create: `tests/kyh_triage/test_context.py`
- Modify: `kyh_triage/cli.py`

**Interfaces:**
- Produces: `kyh_triage.triage.build_kernel(store: InMemoryStore) -> NaiveBayesKernel`
- Produces: `kyh_triage.context.Mode = Literal["demo", "ddxplus", "noisy_or"]`
- Produces: `kyh_triage.context.SessionContext(store: KnowledgeStore, kernel: InferenceKernel, engine: InferenceEngine, names: dict[str, str], prompts: dict[str, str])` (frozen dataclass)
- Produces: `kyh_triage.context.build_context(mode: Mode) -> SessionContext`
- Consumes: `kyh_triage.schema.build_triage_store()`, `schema.display_names()`, `schema.SYMPTOM_PROMPTS`; `kyh_triage.ddxplus.build_store()`, `ddxplus.load_evidences()`, `ddxplus.fetch_file()`, `ddxplus.default_cache_dir()`; `kym.kernel.naive_bayes.NaiveBayesKernel`; `kym_kernels.noisy_or.kernel.NoisyORKernel`, `kym_kernels.noisy_or.config.NoisyORConfig`; `kym.engine.inference.InferenceEngine`; `kym.engine.gating.PreconditionGating`; `kym.config.EngineConfig`, `NaiveBayesConfig`; `kym.kernel.likelihood.SoftLikelihood`.

- [ ] **Step 1: Extract `build_kernel` in `triage.py`**

Open `kyh_triage/triage.py`. Replace the `build_engine` function (it currently constructs the kernel inline) with:

```python
def build_kernel(store: InMemoryStore) -> NaiveBayesKernel:
    """The validated triage tuning's kernel, exposed separately from
    build_engine so callers needing direct kernel access (kyh_debug's
    Debugger requires store+kernel+engine separately) don't have to reach
    inside InferenceEngine, which keeps its kernel private by design."""
    return NaiveBayesKernel(
        store=store,
        likelihood=SoftLikelihood(),
        config=NaiveBayesConfig(confidence_threshold=CONFIDENCE_THRESHOLD),
    )


def build_engine(store: InMemoryStore) -> InferenceEngine:
    """Wire the default kernel + engine with the validated triage tuning."""
    return InferenceEngine(
        store=store,
        kernel=build_kernel(store),
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=MAX_QUESTIONS),
    )
```

`CONFIDENCE_THRESHOLD`/`MAX_QUESTIONS` and all imports in `triage.py` stay exactly as they are — this is a pure extraction, `build_engine`'s external behavior is unchanged.

- [ ] **Step 2: Add a test for `build_kernel`**

Add to `tests/kyh_triage/test_triage.py` (check the file's existing imports first; add only what's missing — it already imports from `kyh_triage`):

```python
from kym.kernel.naive_bayes import NaiveBayesKernel


def test_build_kernel_returns_a_naive_bayes_kernel_over_the_given_store() -> None:
    store = schema.build_triage_store()

    kernel = triage.build_kernel(store)

    assert isinstance(kernel, NaiveBayesKernel)
```

(If `schema` and `triage` are not already imported at module level in `tests/kyh_triage/test_triage.py`, add `from kyh_triage import schema, triage` to its imports.)

- [ ] **Step 3: Run the triage tests**

Run: `uv run pytest tests/kyh_triage/test_triage.py -v`
Expected: all tests PASS, including the new `test_build_kernel_returns_a_naive_bayes_kernel_over_the_given_store`.

- [ ] **Step 4: Create `kyh_triage/context.py`**

```python
"""Builds the (store, kernel, engine, display names, prompts) bundle that
kyh_triage's CLI and kyh_debug's live sessions both need -- one place
owning "which store/kernel for which mode" instead of duplicating it in
every consumer. See docs/superpowers/specs/2026-07-23-kyh-debug-web-design.md."""

from dataclasses import dataclass
from typing import Literal

from kyh_triage import ddxplus, schema, triage
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.base import InferenceKernel
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.storage.base import KnowledgeStore
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.kernel import NoisyORKernel

Mode = Literal["demo", "ddxplus", "noisy_or"]


@dataclass(frozen=True)
class SessionContext:
    """Everything a caller needs to start and inspect a session.

    `kernel` is exposed alongside `engine` because InferenceEngine keeps its
    kernel private by design, and kyh_debug's Debugger needs store+kernel+
    engine as three separate arguments.
    """

    store: KnowledgeStore
    kernel: InferenceKernel
    engine: InferenceEngine
    names: dict[str, str]
    prompts: dict[str, str]


def build_context(mode: Mode) -> SessionContext:
    """Build the store/kernel/engine/display-strings bundle for `mode`.

    "demo": the curated 7-condition schema + NaiveBayesKernel (kyh_triage.schema).
    "ddxplus": the real ingested DDXPlus store + NaiveBayesKernel.
    "noisy_or": the same DDXPlus store, driven by the multi-disease NoisyORKernel
    instead (docs/noisy-or-kernel-spec.md).

    `mode` names the store/kernel choice only -- independent of the CLI's
    `--full` flag, which toggles the red-flag pre-screen and is orthogonal.
    """
    if mode == "demo":
        store = schema.build_triage_store()
        kernel: InferenceKernel = triage.build_kernel(store)
        engine = InferenceEngine(
            store=store,
            kernel=kernel,
            gating=PreconditionGating(),
            config=EngineConfig(max_questions=triage.MAX_QUESTIONS),
        )
        return SessionContext(
            store=store,
            kernel=kernel,
            engine=engine,
            names=schema.display_names(),
            prompts=dict(schema.SYMPTOM_PROMPTS),
        )

    store = ddxplus.build_store()
    kernel = _ddxplus_kernel(store, mode)
    engine = InferenceEngine(
        store=store,
        kernel=kernel,
        gating=PreconditionGating(),
        # Uncapped: the curated demo's MAX_QUESTIONS=15 tuning under-converges
        # on DDXPlus's larger attribute space (verified empirically).
        config=EngineConfig(max_questions=None),
    )
    evidences = ddxplus.load_evidences(
        ddxplus.fetch_file("release_evidences.json", ddxplus.default_cache_dir())
    )
    return SessionContext(
        store=store,
        kernel=kernel,
        engine=engine,
        names={o.id: o.id for o in store.list_objects()},
        prompts={code: meta.question_en for code, meta in evidences.items()},
    )


def _ddxplus_kernel(store: KnowledgeStore, mode: Mode) -> InferenceKernel:
    if mode == "noisy_or":
        return NoisyORKernel(store=store, config=NoisyORConfig())
    return NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
```

- [ ] **Step 5: Write `tests/kyh_triage/test_context.py`**

```python
import urllib.error

import pytest

from kyh_triage import context, schema
from kym.model.enums import SessionMode


def test_build_context_demo_uses_the_curated_schema() -> None:
    ctx = context.build_context("demo")

    assert {o.id for o in ctx.store.list_objects()} == set(schema.CONDITIONS)
    assert ctx.names == schema.display_names()
    assert ctx.prompts == schema.SYMPTOM_PROMPTS
    session = ctx.engine.start_session(SessionMode.GUESS)
    assert ctx.engine.result(session).is_normalized is True


def test_build_context_ddxplus_uses_naive_bayes_over_the_real_store() -> None:
    try:
        ctx = context.build_context("ddxplus")
    except (urllib.error.URLError, OSError) as exc:
        pytest.skip(f"DDXPlus download unavailable: {exc}")

    session = ctx.engine.start_session(SessionMode.GUESS)
    assert ctx.engine.result(session).is_normalized is True
    assert ctx.names
    assert ctx.prompts


def test_build_context_noisy_or_uses_the_non_normalized_kernel() -> None:
    try:
        ctx = context.build_context("noisy_or")
    except (urllib.error.URLError, OSError) as exc:
        pytest.skip(f"DDXPlus download unavailable: {exc}")

    session = ctx.engine.start_session(SessionMode.GUESS)
    assert ctx.engine.result(session).is_normalized is False
```

- [ ] **Step 6: Run the context tests**

Run: `uv run pytest tests/kyh_triage/test_context.py -v`
Expected: `test_build_context_demo_uses_the_curated_schema` PASSES immediately (no network). The other two either PASS (if DDXPlus is cached/reachable) or SKIP with "DDXPlus download unavailable" — both are acceptable outcomes; a FAIL is not.

- [ ] **Step 7: Refactor `kyh_triage/cli.py` to use `context.build_context`**

Replace the import block at the top of the file (everything from `import argparse` through the last `kym_kernels` import) with:

```python
import argparse
import sys

from kyh_triage import context, ddxplus, framing
from kyh_triage.redflags import RED_FLAGS
from kyh_triage.session_types import Question
from kym.engine.inference import InferenceEngine
from kym.engine.session import Session
from kym.kernel.base import Candidate
from kym.model.enums import SessionMode
from kym.storage.base import KnowledgeStore
```

Delete the `_ddxplus_engine` and `_noisy_or_engine` functions entirely (their logic now lives in `kyh_triage/context.py`).

Change the `store` parameter type in both `_run_ddxplus_prelude` and `_run_common_symptom_checklist` from `InMemoryStore` to `KnowledgeStore` (the only capability either function actually uses is `ddxplus.common_symptoms(store)`, which already accepts `KnowledgeStore`):

```python
def _run_ddxplus_prelude(
    engine: InferenceEngine,
    session: Session,
    store: KnowledgeStore,
    prompts: dict[str, str],
) -> Session | None:
```

```python
def _run_common_symptom_checklist(
    engine: InferenceEngine,
    session: Session,
    store: KnowledgeStore,
    prompts: dict[str, str],
) -> Session | None:
```

Replace the entire `main` function with:

```python
def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    mode: context.Mode = "noisy_or" if args.noisy_or else "ddxplus" if args.ddxplus else "demo"
    if mode != "demo":
        print(_CLEAR + _header())
        print("\n Building store from real DDXPlus data (cached after first run)...")
    ctx = context.build_context(mode)

    # 1. Emergency pre-screen (with fat-finger confirmation) -- opt-in via --full.
    print(_CLEAR + _header())
    if args.full:
        rc = _run_prescreen()
        if rc is not None:
            return rc

    # 2. Belief-driven questioning with a live top-k.
    session = ctx.engine.start_session(SessionMode.GUESS)
    if mode != "demo":
        session = _run_ddxplus_prelude(ctx.engine, session, ctx.store, ctx.prompts)
        if session is None:
            print("\n (ended)")
            return 0
    return _run_triage_loop(ctx.engine, session, ctx.names, ctx.prompts, use_margin_stop=args.ddxplus)
```

- [ ] **Step 8: Run the full test suite and lint gates**

Run: `uv run pytest -v`
Expected: all tests PASS (or the two network-dependent `test_context.py` tests SKIP).

Run: `uv run ruff check kyh_triage tests`
Expected: no violations. If `ruff` flags an unused import in `cli.py`, remove it — every import listed in Step 7 is used; anything else was moved to `context.py`.

Run: `uv run ty check`
Expected: no errors.

- [ ] **Step 9: Manual smoke test of the unchanged CLI**

Run: `uv run kyh` (demo path) and answer a couple of questions — confirm it behaves exactly as before (same prompts, same top-k display).

Run: `uv run kyh --ddxplus` — confirm the SEX question and common-symptom checklist still appear, and the differential still displays.

- [ ] **Step 10: Commit**

```bash
git add kyh_triage/triage.py kyh_triage/context.py kyh_triage/cli.py tests/kyh_triage/test_triage.py tests/kyh_triage/test_context.py
git commit -m "refactor(kyh): extract store/kernel/engine construction into kyh_triage.context

Both the CLI and the upcoming debug web server need identical
store/kernel/engine wiring per mode; this removes the duplication and
exposes the kernel directly (InferenceEngine keeps it private)."
```

---

### Task 2: `kyh_debug/gating_explain.py`

**Files:**
- Create: `kyh_debug/__init__.py`
- Create: `kyh_debug/gating_explain.py`
- Test: `tests/kyh_debug/test_gating_explain.py`

**Interfaces:**
- Consumes: `kym.model.attribute.Attribute` (`.precondition: Predicate | None`), `kym.model.predicate.Predicate` (`.clauses: list[tuple[str, set[str]]]`) — both existing, frozen, public.
- Produces: `kyh_debug.gating_explain.UnmetClause(attribute_id: str, expected: list[str], actual: str | None)` (frozen dataclass); `kyh_debug.gating_explain.explain_gating(attribute: Attribute, answers: Mapping[str, str]) -> list[UnmetClause]`.

- [ ] **Step 1: Create the empty package marker**

Create `kyh_debug/__init__.py` with no content (0 bytes) — same convention as `kyh_triage/__init__.py`.

- [ ] **Step 2: Write the failing tests**

Create `tests/kyh_debug/test_gating_explain.py`:

```python
from kyh_debug.gating_explain import UnmetClause, explain_gating
from kym.model.attribute import Attribute
from kym.model.predicate import Predicate


def test_no_precondition_is_always_eligible() -> None:
    attribute = Attribute(id="cough", value_space=["yes", "no"])

    assert explain_gating(attribute, {}) == []


def test_unmet_single_clause_reports_expected_and_actual() -> None:
    attribute = Attribute(
        id="E_167",
        value_space=["yes", "no"],
        precondition=Predicate(clauses=[("SEX", {"F"})]),
    )

    result = explain_gating(attribute, {"SEX": "M"})

    assert result == [UnmetClause(attribute_id="SEX", expected=["F"], actual="M")]


def test_unmet_clause_not_yet_answered_reports_actual_as_none() -> None:
    attribute = Attribute(
        id="E_167",
        value_space=["yes", "no"],
        precondition=Predicate(clauses=[("SEX", {"F"})]),
    )

    result = explain_gating(attribute, {})

    assert result == [UnmetClause(attribute_id="SEX", expected=["F"], actual=None)]


def test_multi_clause_precondition_reports_only_unmet_clauses() -> None:
    attribute = Attribute(
        id="antecedent_1",
        value_space=["yes", "no"],
        precondition=Predicate(clauses=[("SEX", {"F"}), ("cough", {"yes", "probably_yes"})]),
    )

    result = explain_gating(attribute, {"SEX": "F"})

    assert result == [
        UnmetClause(attribute_id="cough", expected=["probably_yes", "yes"], actual=None)
    ]


def test_all_clauses_satisfied_is_eligible() -> None:
    attribute = Attribute(
        id="antecedent_1",
        value_space=["yes", "no"],
        precondition=Predicate(clauses=[("SEX", {"F"}), ("cough", {"yes", "probably_yes"})]),
    )

    result = explain_gating(attribute, {"SEX": "F", "cough": "yes"})

    assert result == []
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `uv run pytest tests/kyh_debug/test_gating_explain.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_debug.gating_explain'`.

- [ ] **Step 4: Implement `kyh_debug/gating_explain.py`**

```python
"""Structured reasons an attribute's gating precondition is unmet -- pure,
reads only public Attribute/Predicate/answers data. Never touches
BeliefState, never imports kym.debug (this explains eligibility, not
belief). See docs/superpowers/specs/2026-07-23-kyh-debug-web-design.md."""

from collections.abc import Mapping
from dataclasses import dataclass

from kym.model.attribute import Attribute


@dataclass(frozen=True)
class UnmetClause:
    """One failing clause of an attribute's precondition.

    `actual` is None when the clause's attribute hasn't been answered yet,
    as opposed to being answered with a disallowed value -- the frontend
    renders these two cases differently.
    """

    attribute_id: str
    expected: list[str]
    actual: str | None


def explain_gating(attribute: Attribute, answers: Mapping[str, str]) -> list[UnmetClause]:
    """Every unmet clause in `attribute`'s precondition, in clause order.
    Empty list means eligible (no precondition, or every clause satisfied)."""
    if attribute.precondition is None:
        return []
    return [
        UnmetClause(
            attribute_id=clause_attribute_id,
            expected=sorted(allowed_values),
            actual=answers.get(clause_attribute_id),
        )
        for clause_attribute_id, allowed_values in attribute.precondition.clauses
        if answers.get(clause_attribute_id) not in allowed_values
    ]
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests/kyh_debug/test_gating_explain.py -v`
Expected: all 5 tests PASS.

- [ ] **Step 6: Lint**

Run: `uv run ruff check kyh_debug tests/kyh_debug`
Expected: no violations.

Run: `uv run ty check`
Expected: no errors.

- [ ] **Step 7: Commit**

```bash
git add kyh_debug/__init__.py kyh_debug/gating_explain.py tests/kyh_debug/test_gating_explain.py
git commit -m "feat(kyh-debug): add explain_gating, structured reasons for unmet preconditions"
```

---

### Task 3: `kyh_debug/sessions.py`

**Files:**
- Create: `kyh_debug/sessions.py`
- Test: `tests/kyh_debug/test_sessions.py`

**Interfaces:**
- Consumes: `kyh_triage.context.Mode`, `SessionContext`, `build_context` (Task 1); `kyh_debug.gating_explain.explain_gating`, `UnmetClause` (Task 2); `kym.debug.debugger.Debugger` (existing, unmodified); `kym.engine.session.Session`; `kym.model.enums.SessionMode`.
- Produces: `kyh_debug.sessions.SessionManager` with methods `create(mode: str) -> dict[str, Any]`, `state(session_id: str) -> dict[str, Any]`, `answer(session_id: str, attribute_id: str, answer: str) -> dict[str, Any]`, `undo(session_id: str) -> dict[str, Any]`, `candidate_cells(session_id: str, object_id: str) -> dict[str, Any]`. `create` raises `KeyError` for an unknown mode; all methods raise `KeyError` for an unknown `session_id`. The returned dict matches the "State dict shape" in the design spec (`session_id`, `mode`, `answers`, `asked`, `stopped`, `stop_reason`, `can_undo`, `ranked`, `is_normalized`, `next_question`, `eligible_ranking`, `ineligible`); `candidate_cells` returns `{"object_id": ..., "cells": {...}}`.

- [ ] **Step 1: Write the failing tests**

Create `tests/kyh_debug/test_sessions.py`:

```python
import pytest

from kyh_debug.sessions import SessionManager


def test_create_unknown_mode_raises_keyerror() -> None:
    manager = SessionManager()

    with pytest.raises(KeyError):
        manager.create("not_a_real_mode")


def test_state_unknown_session_id_raises_keyerror() -> None:
    manager = SessionManager()

    with pytest.raises(KeyError):
        manager.state("does-not-exist")


def test_create_demo_session_starts_with_a_question_and_no_undo() -> None:
    manager = SessionManager()

    state = manager.create("demo")

    assert state["mode"] == "demo"
    assert state["answers"] == {}
    assert state["can_undo"] is False
    assert state["stopped"] is False
    assert state["next_question"] is not None
    assert state["ranked"]
    assert state["eligible_ranking"]


def test_answer_updates_state_and_enables_undo() -> None:
    manager = SessionManager()
    state = manager.create("demo")
    session_id = state["session_id"]
    attr_id = state["next_question"]["attribute_id"]

    updated = manager.answer(session_id, attr_id, "yes")

    assert updated["answers"] == {attr_id: "yes"}
    assert updated["asked"] == [attr_id]
    assert updated["can_undo"] is True


def test_undo_reverts_the_last_answer() -> None:
    manager = SessionManager()
    state = manager.create("demo")
    session_id = state["session_id"]
    attr_id = state["next_question"]["attribute_id"]
    manager.answer(session_id, attr_id, "yes")

    reverted = manager.undo(session_id)

    assert reverted["answers"] == {}
    assert reverted["can_undo"] is False


def test_undo_with_no_prior_answer_is_a_no_op() -> None:
    manager = SessionManager()
    state = manager.create("demo")
    session_id = state["session_id"]

    reverted = manager.undo(session_id)

    assert reverted["answers"] == {}
    assert reverted["can_undo"] is False


def test_candidate_cells_reports_counts_for_answered_attributes() -> None:
    manager = SessionManager()
    state = manager.create("demo")
    session_id = state["session_id"]
    attr_id = state["next_question"]["attribute_id"]
    manager.answer(session_id, attr_id, "yes")
    object_id = state["ranked"][0]["object_id"]

    detail = manager.candidate_cells(session_id, object_id)

    assert detail["object_id"] == object_id
    assert attr_id in detail["cells"]
    assert "mean" in detail["cells"][attr_id]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/kyh_debug/test_sessions.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_debug.sessions'`.

- [ ] **Step 3: Implement `kyh_debug/sessions.py`**

```python
"""In-memory session registry for the debug web server: one InferenceEngine
session per debug session, full undo history via a list of immutable
Session snapshots, and the combined state dict the API returns. One global
lock -- a local single-developer debug tool, not a concurrent service. See
docs/superpowers/specs/2026-07-23-kyh-debug-web-design.md."""

import threading
import uuid
from dataclasses import dataclass
from typing import Any, cast

from kyh_debug.gating_explain import explain_gating
from kyh_triage.context import Mode, SessionContext, build_context
from kym.debug.debugger import Debugger
from kym.engine.session import Session
from kym.model.enums import SessionMode

_RANKED_LIMIT = 10
_VALID_MODES: frozenset[str] = frozenset({"demo", "ddxplus", "noisy_or"})


@dataclass
class _SessionRecord:
    mode: str
    context: SessionContext
    debugger: Debugger
    history: list[Session]


class SessionManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, _SessionRecord] = {}

    def create(self, mode: str) -> dict[str, Any]:
        if mode not in _VALID_MODES:
            raise KeyError(mode)
        ctx = build_context(cast(Mode, mode))
        session = ctx.engine.start_session(SessionMode.GUESS)
        debugger = Debugger(store=ctx.store, kernel=ctx.kernel, engine=ctx.engine)
        with self._lock:
            session_id = uuid.uuid4().hex
            self._records[session_id] = _SessionRecord(
                mode=mode, context=ctx, debugger=debugger, history=[session]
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
        "mode": record.mode,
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/kyh_debug/test_sessions.py -v`
Expected: all 7 tests PASS.

- [ ] **Step 5: Lint**

Run: `uv run ruff check kyh_debug tests/kyh_debug`
Expected: no violations.

Run: `uv run ty check`
Expected: no errors.

- [ ] **Step 6: Commit**

```bash
git add kyh_debug/sessions.py tests/kyh_debug/test_sessions.py
git commit -m "feat(kyh-debug): add SessionManager, in-memory debug sessions with undo"
```

---

### Task 4: `kyh_debug/server.py` + console script

**Files:**
- Create: `kyh_debug/server.py`
- Test: `tests/kyh_debug/test_server.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Consumes: `kyh_debug.sessions.SessionManager` (Task 3).
- Produces: `kyh_debug.server.DebugRequestHandler` (a `BaseHTTPRequestHandler` subclass); `kyh_debug.server.main(argv: list[str] | None = None) -> int`. Routes: `POST /api/sessions`, `GET /api/sessions/{id}`, `POST /api/sessions/{id}/answer`, `POST /api/sessions/{id}/undo`, `GET /api/sessions/{id}/candidate/{object_id}`, `GET /` and any other path serves `kyh_debug/static/*`.

- [ ] **Step 1: Write the failing tests**

Create `tests/kyh_debug/test_server.py`:

```python
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import ThreadingHTTPServer

import pytest

from kyh_debug.server import DebugRequestHandler


@pytest.fixture
def running_server() -> Iterator[int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), DebugRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    yield port
    server.shutdown()
    thread.join()


def _get(port: int, path: str) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")  # noqa: S310
    try:
        with urllib.request.urlopen(req) as resp:  # noqa: S310
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _post(port: int, path: str, body: dict) -> tuple[int, dict]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(  # noqa: S310
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:  # noqa: S310
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_static_root_serves_index_html(running_server: int) -> None:
    req = urllib.request.Request(f"http://127.0.0.1:{running_server}/")  # noqa: S310
    with urllib.request.urlopen(req) as resp:  # noqa: S310
        assert resp.status == 200
        assert b"<html" in resp.read().lower()


def test_full_route_cycle(running_server: int) -> None:
    port = running_server

    status, state = _post(port, "/api/sessions", {"mode": "demo"})
    assert status == 200
    session_id = state["session_id"]
    assert state["can_undo"] is False

    status, state = _get(port, f"/api/sessions/{session_id}")
    assert status == 200

    attr_id = state["next_question"]["attribute_id"]
    status, state = _post(
        port,
        f"/api/sessions/{session_id}/answer",
        {"attribute_id": attr_id, "answer": "yes"},
    )
    assert status == 200
    assert state["can_undo"] is True

    status, state = _post(port, f"/api/sessions/{session_id}/undo", {})
    assert status == 200
    assert state["can_undo"] is False

    object_id = state["ranked"][0]["object_id"]
    status, detail = _get(port, f"/api/sessions/{session_id}/candidate/{object_id}")
    assert status == 200
    assert detail["object_id"] == object_id


def test_unknown_session_id_is_404(running_server: int) -> None:
    status, body = _get(running_server, "/api/sessions/does-not-exist")
    assert status == 404
    assert "error" in body


def test_unknown_mode_is_400(running_server: int) -> None:
    status, body = _post(running_server, "/api/sessions", {"mode": "not_real"})
    assert status == 400
    assert "error" in body


def test_malformed_json_body_is_400(running_server: int) -> None:
    req = urllib.request.Request(  # noqa: S310
        f"http://127.0.0.1:{running_server}/api/sessions",
        data=b"not json",
        headers={"Content-Type": "application/json"},
    )
    try:
        urllib.request.urlopen(req)  # noqa: S310
        raise AssertionError("expected HTTPError")
    except urllib.error.HTTPError as exc:
        assert exc.code == 400
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/kyh_debug/test_server.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_debug.server'`.

- [ ] **Step 3: Implement `kyh_debug/server.py`**

```python
"""Stdlib-only HTTP server for the kyh_debug live session UI: a small JSON
API over SessionManager, plus static file serving for the frontend. No
framework -- 5 API routes doesn't need one. See
docs/superpowers/specs/2026-07-23-kyh-debug-web-design.md."""

import argparse
import json
import re
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from kyh_debug.sessions import SessionManager

_STATIC_DIR = Path(__file__).parent / "static"
_CONTENT_TYPES = {".html": "text/html", ".css": "text/css", ".js": "application/javascript"}

_SESSIONS_RE = re.compile(r"^/api/sessions/(?P<id>[^/]+)$")
_ANSWER_RE = re.compile(r"^/api/sessions/(?P<id>[^/]+)/answer$")
_UNDO_RE = re.compile(r"^/api/sessions/(?P<id>[^/]+)/undo$")
_CANDIDATE_RE = re.compile(r"^/api/sessions/(?P<id>[^/]+)/candidate/(?P<object_id>[^/]+)$")

# ponytail: module-level singleton -- one process, one in-memory registry;
# no dependency injection needed for a local single-developer debug tool.
_manager = SessionManager()


class DebugRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        try:
            self._route_get()
        except Exception as exc:  # noqa: BLE001 -- last-resort 500, see spec's error handling
            self._error(500, str(exc))

    def _route_get(self) -> None:
        match = _CANDIDATE_RE.match(self.path)
        if match:
            self._handle(lambda: _manager.candidate_cells(match["id"], match["object_id"]))
            return
        match = _SESSIONS_RE.match(self.path)
        if match:
            self._handle(lambda: _manager.state(match["id"]))
            return
        self._serve_static()

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._route_post()
        except Exception as exc:  # noqa: BLE001 -- last-resort 500, see spec's error handling
            self._error(500, str(exc))

    def _route_post(self) -> None:
        if self.path == "/api/sessions":
            body = self._read_json()
            if body is None:
                return
            mode = body.get("mode")
            if not isinstance(mode, str):
                self._error(400, "missing required field: mode")
                return
            self._handle(lambda: _manager.create(mode), not_found_status=400)
            return

        match = _ANSWER_RE.match(self.path)
        if match:
            body = self._read_json()
            if body is None:
                return
            attribute_id, answer = body.get("attribute_id"), body.get("answer")
            if not isinstance(attribute_id, str) or not isinstance(answer, str):
                self._error(400, "missing required field: attribute_id/answer")
                return
            self._handle(lambda: _manager.answer(match["id"], attribute_id, answer))
            return

        match = _UNDO_RE.match(self.path)
        if match:
            self._handle(lambda: _manager.undo(match["id"]))
            return

        self._error(404, f"no such route: {self.path}")

    def _handle(
        self, call: Callable[[], dict[str, Any]], *, not_found_status: int = 404
    ) -> None:
        try:
            self._respond(200, call())
        except KeyError as exc:
            self._error(not_found_status, f"not found: {exc}")

    def _read_json(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            self._error(400, "malformed JSON body")
            return None
        if not isinstance(body, dict):
            self._error(400, "JSON body must be an object")
            return None
        return body

    def _serve_static(self) -> None:
        rel = "index.html" if self.path == "/" else self.path.lstrip("/")
        path = (_STATIC_DIR / rel).resolve()
        if not path.is_relative_to(_STATIC_DIR.resolve()) or not path.is_file():
            self._error(404, f"no such file: {self.path}")
            return
        content_type = _CONTENT_TYPES.get(path.suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _respond(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._respond(status, {"error": message})

    def log_message(self, log_format: str, *args: Any) -> None:
        pass  # ponytail: silence the default access log; not needed for a local debug tool


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Know-Your-Health live debug web UI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="don't auto-open a browser tab")
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), DebugRequestHandler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"kyh-debug serving at {url}")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Note the `create` route passes `not_found_status=400` to `_handle` — `SessionManager.create` raises `KeyError` for an unknown *mode*, and this is the only route where a `KeyError` means a bad request rather than a missing resource, so it maps to 400 instead of the default 404.

Note `do_GET`/`do_POST` each wrap their real dispatch (`_route_get`/`_route_post`) in a try/except: `_handle`'s own `except KeyError` still produces the 400/404 mapping for expected lookup failures, but anything else that reaches all the way up (e.g. a network error inside `_manager.create` when building the real DDXPlus store) is caught by this outer layer and turned into the 500-with-message the spec's error handling section requires, instead of silently dropping the connection (stdlib's `BaseHTTPRequestHandler` does not do this for you).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/kyh_debug/test_server.py -v`
Expected: all 5 tests PASS.

- [ ] **Step 5: Add the console script and lint ignore to `pyproject.toml`**

In the `[project.scripts]` table, add:

```toml
[project.scripts]
kym = "kym.cli:main"
kyh = "kyh_triage.cli:main"
kyh-debug = "kyh_debug.server:main"
```

In `[tool.ruff.lint.per-file-ignores]`, add a new entry (this file prints its own startup URL, same rationale as the existing `kyh_triage/cli.py` entry):

```toml
"kyh_debug/server.py" = ["T201"]
```

- [ ] **Step 6: Lint**

Run: `uv run ruff check kyh_debug tests/kyh_debug`
Expected: no violations.

Run: `uv run ty check`
Expected: no errors.

- [ ] **Step 7: Commit**

```bash
git add kyh_debug/server.py tests/kyh_debug/test_server.py pyproject.toml
git commit -m "feat(kyh-debug): add the stdlib HTTP server, JSON API, and kyh-debug script"
```

---

### Task 5: Frontend (`kyh_debug/static/`)

**Files:**
- Create: `kyh_debug/static/index.html`
- Create: `kyh_debug/static/style.css`
- Create: `kyh_debug/static/app.js`

**Interfaces:**
- Consumes: the JSON API from Task 4 (`POST /api/sessions`, `GET /api/sessions/{id}`, `POST /api/sessions/{id}/answer`, `POST /api/sessions/{id}/undo`, `GET /api/sessions/{id}/candidate/{object_id}`) and the exact state-dict shape produced by `kyh_debug/sessions.py`'s `_build_state`.
- Produces: nothing consumed by later tasks (this is the last task).

- [ ] **Step 1: Create `kyh_debug/static/index.html`**

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>KYH Debug</title>
  <link rel="stylesheet" href="/style.css" />
</head>
<body>
  <div id="app"></div>
  <script src="/app.js"></script>
</body>
</html>
```

- [ ] **Step 2: Create `kyh_debug/static/style.css`**

```css
body {
  font-family: system-ui, sans-serif;
  margin: 0;
  padding: 1rem;
  color: #111;
  background: #fff;
}

@media (prefers-color-scheme: dark) {
  body { color: #eee; background: #1a1a1a; }
}

.mode-picker { display: flex; gap: 1rem; align-items: center; }
.mode-option { display: flex; gap: 0.25rem; align-items: center; }

.layout {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 1rem;
  margin-top: 1rem;
}

.panel {
  border: 1px solid #8884;
  border-radius: 6px;
  padding: 0.75rem;
}

.right-panel {
  max-height: 70vh;
  overflow-y: auto;
}

.bar-row { cursor: pointer; margin-bottom: 0.5rem; }
.bar-label { font-size: 0.85rem; margin-bottom: 0.15rem; }
.bar { height: 10px; background: #4a90d9; border-radius: 3px; }

.answer-buttons { display: flex; gap: 0.5rem; margin: 0.75rem 0; flex-wrap: wrap; }
.answer-buttons button { padding: 0.4rem 0.8rem; }

.ranking-row, .ineligible-row, .cell-row { font-size: 0.8rem; padding: 0.15rem 0; }
.ranking-row.chosen { font-weight: bold; color: #2a8; }

.trace-log { margin-top: 1rem; font-family: monospace; font-size: 0.8rem; }
```

- [ ] **Step 3: Create `kyh_debug/static/app.js`**

```js
"use strict";

let state = null;
let sessionId = null;
const ui = { scrollTop: 0, rankingOpen: true, ineligibleOpen: false };

async function api(method, path, body) {
  const opts = { method };
  if (body !== undefined) {
    opts.headers = { "Content-Type": "application/json" };
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function el(tag, attrs, children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (key === "onclick") node.addEventListener("click", value);
    else if (key === "class") node.className = value;
    else if (value !== null && value !== undefined) node.setAttribute(key, value);
  }
  for (const child of children || []) {
    node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function renderModePicker() {
  const modes = ["demo", "ddxplus", "noisy_or"];
  const radios = modes.map((mode) =>
    el("label", { class: "mode-option" }, [
      el(
        "input",
        Object.assign({ type: "radio", name: "mode", value: mode }, mode === "demo" ? { checked: "checked" } : {}),
        []
      ),
      ` ${mode}`,
    ])
  );
  const startBtn = el("button", { onclick: onStart }, ["Start"]);
  return el("div", { class: "mode-picker" }, [...radios, startBtn]);
}

async function onStart() {
  const chosen = document.querySelector('input[name="mode"]:checked');
  const mode = chosen ? chosen.value : "demo";
  state = await api("POST", "/api/sessions", { mode });
  sessionId = state.session_id;
  render();
}

async function onAnswer(attributeId, answer) {
  state = await api("POST", `/api/sessions/${sessionId}/answer`, {
    attribute_id: attributeId,
    answer,
  });
  render();
}

async function onUndo() {
  state = await api("POST", `/api/sessions/${sessionId}/undo`, {});
  render();
}

async function onCandidateClick(objectId) {
  const detail = await api("GET", `/api/sessions/${sessionId}/candidate/${objectId}`);
  renderCandidateDetail(objectId, detail);
}

function renderRanked() {
  const bars = state.ranked.map((c) => {
    const pct = Math.max(0, Math.min(100, c.score * 100));
    const bar = el("div", { class: "bar", style: `width:${pct}%` }, []);
    const label = el("div", { class: "bar-label" }, [`${c.name} (${pct.toFixed(1)}%)`]);
    return el("div", { class: "bar-row", onclick: () => onCandidateClick(c.object_id) }, [label, bar]);
  });
  return el("div", { class: "panel left-panel" }, [
    el("h3", {}, ["Ranked candidates"]),
    ...bars,
    el("div", { id: "candidate-detail" }, []),
  ]);
}

function renderCandidateDetail(objectId, detail) {
  const container = document.getElementById("candidate-detail");
  if (!container) return;
  container.innerHTML = "";
  container.appendChild(el("h4", {}, [`Evidence: ${objectId}`]));
  for (const [attrId, cell] of Object.entries(detail.cells)) {
    container.appendChild(
      el("div", { class: "cell-row" }, [
        `${attrId}: mean=${JSON.stringify(cell.mean)} confidence=${cell.confidence.toFixed(3)} state=${cell.state}`,
      ])
    );
  }
}

function renderQuestion() {
  if (state.stopped || !state.next_question) {
    return el("div", { class: "panel center-panel" }, [
      el("h3", {}, ["Differential settled"]),
      el("div", {}, [`Reason: ${state.stop_reason || "no more eligible questions"}`]),
    ]);
  }
  const q = state.next_question;
  const buttons = q.value_space.map((value) =>
    el("button", { onclick: () => onAnswer(q.attribute_id, value) }, [value])
  );
  const undoBtn = el(
    "button",
    state.can_undo ? { onclick: onUndo } : { disabled: "disabled" },
    ["Undo"]
  );
  return el("div", { class: "panel center-panel" }, [
    el("h3", {}, ["Current question"]),
    el("div", { class: "question-prompt" }, [q.prompt]),
    el("div", { class: "answer-buttons" }, buttons),
    undoBtn,
  ]);
}

function renderRightPanel() {
  const rankingRows = state.eligible_ranking.map((entry) =>
    el("div", { class: entry.chosen ? "ranking-row chosen" : "ranking-row" }, [
      `${entry.attribute_id} (${entry.information_gain.toFixed(4)}) ${entry.prompt}`,
    ])
  );
  const rankingSection = el("details", ui.rankingOpen ? { open: "open" } : {}, [
    el("summary", {}, ["Question ranking"]),
    ...rankingRows,
  ]);

  const ineligibleRows = state.ineligible.map((entry) => {
    const reasonText = entry.reasons
      .map((r) =>
        r.actual === null
          ? `${r.attribute_id}: needs ${r.expected.join("/")}, not yet answered`
          : `${r.attribute_id}: needs ${r.expected.join("/")}, got ${r.actual}`
      )
      .join("; ");
    return el("div", { class: "ineligible-row" }, [`${entry.attribute_id}: ${reasonText}`]);
  });
  const ineligibleSection = el("details", ui.ineligibleOpen ? { open: "open" } : {}, [
    el("summary", {}, ["Why not eligible"]),
    ...ineligibleRows,
  ]);

  return el("div", { class: "panel right-panel" }, [rankingSection, ineligibleSection]);
}

function renderTrace() {
  const lines = Object.entries(state.answers).map(([attrId, answer]) =>
    el("div", {}, [`${attrId}: ${answer}`])
  );
  return el("div", { class: "trace-log" }, [el("h3", {}, ["Trace"]), ...lines]);
}

function saveUiState() {
  const right = document.querySelector(".right-panel");
  ui.scrollTop = right ? right.scrollTop : ui.scrollTop;
  const detailsEls = document.querySelectorAll(".right-panel details");
  if (detailsEls[0]) ui.rankingOpen = detailsEls[0].open;
  if (detailsEls[1]) ui.ineligibleOpen = detailsEls[1].open;
}

function restoreUiState() {
  const right = document.querySelector(".right-panel");
  if (right) right.scrollTop = ui.scrollTop;
}

function render() {
  saveUiState();
  const app = document.getElementById("app");
  app.innerHTML = "";
  if (!state) {
    app.appendChild(renderModePicker());
    return;
  }
  app.appendChild(el("div", { class: "layout" }, [renderRanked(), renderQuestion(), renderRightPanel()]));
  app.appendChild(renderTrace());
  restoreUiState();
}

render();
```

- [ ] **Step 4: Manual verification (no automated browser test in this plan)**

Start the server:

```bash
uv run kyh-debug --no-open --port 8765
```

In a browser, open `http://127.0.0.1:8765/` and verify:
1. The mode picker appears with "demo" pre-selected; clicking "Start" shows a ranked candidate list, a current question with answer buttons, a "Question ranking" panel, and (initially empty or populated) "Why not eligible" panel.
2. Answering a question updates the ranked bars, adds a line to the Trace log at the bottom, and enables the "Undo" button.
3. Clicking "Undo" reverts the last answer, disables "Undo" again (if no more history), and the Trace log's last line disappears.
4. Clicking a ranked candidate's bar shows an "Evidence: `<object_id>`" section listing raw cell counts for every answered attribute so far.
5. Expand/collapse the "Question ranking" and "Why not eligible" `<details>` sections, answer another question, and confirm the sections' open/closed state and the right panel's scroll position are preserved across the re-render (this is the scroll/collapse-state fix from spec review).
6. Switch `--ddxplus` mode by restarting the picker (reload the page, select "ddxplus", click Start) and confirm it works against the real store (may take a few seconds on first run while DDXPlus downloads).

Stop the server with `Ctrl+C`.

- [ ] **Step 5: Confirm the server's static-file test still passes**

Run: `uv run pytest tests/kyh_debug/test_server.py -v`
Expected: `test_static_root_serves_index_html` and `test_full_route_cycle` still PASS (they now serve the real `index.html`/exercise the real UI-facing state shape).

- [ ] **Step 6: Full-suite and lint gate**

Run: `uv run pytest -v`
Expected: all tests PASS (or skip only the two network-dependent `test_context.py` cases from Task 1).

Run: `uv run ruff check`
Expected: no violations across the whole repo.

Run: `uv run ty check`
Expected: no errors.

- [ ] **Step 7: Commit**

```bash
git add kyh_debug/static/index.html kyh_debug/static/style.css kyh_debug/static/app.js
git commit -m "feat(kyh-debug): add the live debug web frontend (belief bars, IG ranking, gating, trace)"
```

---

## Post-plan spec sync

After Task 1 lands, patch `docs/superpowers/specs/2026-07-23-kyh-debug-web-design.md`'s `SessionContext` code block and surrounding prose to include the `kernel: InferenceKernel` field (see "Spec deviation found during planning" above), so the committed spec matches the shipped shape. Commit that patch alongside or immediately after Task 1's commit.
