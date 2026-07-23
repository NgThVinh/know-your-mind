# KYH Debug Web — Design Spec

**Status:** Approved for planning.
**Scope:** One cohesive slice — a local, single-user debug web UI for `kyh_triage` sessions.
**Depends on:** `kym` (frozen, read-only), `kym_kernels/noisy_or`, `kyh_triage` (existing app).
**Never touches:** `kym/`. No new runtime dependency (stdlib only: `http.server`, `json`, `webbrowser`).

## Purpose

`kyh_triage`'s CLI hides most of what the engine is doing at each step: why a
question was chosen over alternatives, why other attributes aren't eligible
yet, and what raw evidence backs each candidate. `kym/debug/` already exposes
this as plain dicts (`Debugger.explain_question_choice`, `explain_result`,
`explain_cell`, `snapshot`) but nothing renders it. This slice builds a local
web UI that drives a live session and visualizes/traces as much of that
internal state as possible at every step, for development debugging only —
not a patient-facing feature.

## Architecture

A new sibling package `kyh_debug/`, same dependency direction as
`kyh_triage` (apps → kernels → core, one-way). It is a stdlib-only HTTP
server (`http.server.ThreadingHTTPServer`) exposing a small JSON API, plus a
static vanilla-JS/HTML/CSS single-page frontend served from disk. No
frontend build step, no CDN (must work offline), no new dependency added to
`pyproject.toml`.

**Prerequisite refactor:** `kyh_triage/cli.py:main()` currently inlines the
"build store + engine + display names + prompts" logic, branching on
whether `--ddxplus`/`--noisy-or` was passed. The debug server needs the
identical construction. Extract it into a new `kyh_triage/context.py`:

```python
@dataclass(frozen=True)
class SessionContext:
    store: KnowledgeStore
    kernel: InferenceKernel  # exposed alongside engine: InferenceEngine keeps its
                             # kernel private, and kyh_debug's Debugger needs
                             # store+kernel+engine as three separate arguments
    engine: InferenceEngine
    names: dict[str, str]
    prompts: dict[str, str]

def build_context(mode: Literal["demo", "ddxplus", "noisy_or"]) -> SessionContext: ...
```

`mode` names the store/kernel choice only — deliberately independent of the
CLI's `--full` flag, which toggles the red-flag pre-screen and is orthogonal
(the CLI's default/no-flag path and its `--full` path both use the same
`"demo"` store; `--full` only decides whether `_run_prescreen` runs first).
`cli.py:main()` is refactored to call `build_context` instead of duplicating
the logic. Pure extraction — CLI behavior is unchanged.

## Components

### `kyh_triage/context.py` (new, existing package)

As above. Unit tested directly (`build_context("ddxplus")` returns a
`NaiveBayesKernel`-backed engine over the real store, etc. — mirrors
existing `tests/kyh_triage/` fixtures).

### `kyh_debug/gating_explain.py`

```python
@dataclass(frozen=True)
class UnmetClause:
    attribute_id: str
    expected: list[str]        # sorted allowed_values
    actual: str | None         # None if not yet answered

def explain_gating(attribute: Attribute, answers: Mapping[str, str]) -> list[UnmetClause]:
    """Structured reasons an attribute's precondition clauses are unmet.
    Empty list means eligible (no precondition, or all clauses satisfied).
    Reads only public Attribute/Predicate/answers data -- never touches
    BeliefState, never imports kym.debug."""
```

For each `(attribute_id, allowed_values)` clause in
`attribute.precondition.clauses` that fails, produce one
`UnmetClause(attribute_id, expected=sorted(allowed_values), actual=answers.get(attribute_id))`
(`actual=None` means not yet answered — the frontend renders that case as
"not yet answered" instead of a wrong-value diff, and can colorize
expected/actual independently instead of parsing a sentence). If
`attribute.precondition is None`, return `[]`. The server serializes each
`UnmetClause` via `dataclasses.asdict`.

### `kyh_debug/sessions.py`

```python
class SessionManager:
    def create(self, mode: str) -> dict[str, Any]: ...          # -> state
    def state(self, session_id: str) -> dict[str, Any]: ...
    def answer(self, session_id: str, attribute_id: str, answer: str) -> dict[str, Any]: ...
    def undo(self, session_id: str) -> dict[str, Any]: ...
    def candidate_cells(self, session_id: str, object_id: str) -> dict[str, Any]: ...
```

Internally: `dict[str, _SessionRecord]` where
`_SessionRecord = (context: SessionContext, debugger: Debugger, history: list[Session])`.
One `threading.Lock` guards all dict/list mutation *(ponytail: single global
lock — this is a local single-developer debug tool, not a concurrent
service; upgrade to per-session locks only if that stops being true)*.
`history` stores only `Session` objects (belief + answers + asked + live —
the same lightweight frozen dataclass the engine already threads through
every `apply_answer` call); the richer dicts (`ranked`, `eligible_ranking`,
`ineligible`, cell drill-downs) are computed on demand from whichever
`Session` is current, never cached in history. A debug session would need
tens of thousands of answers before this becomes a real memory concern,
which is far past what a manual click-through session produces.

- `create`: generates a `uuid4` hex id, calls `context.build_context(mode)`,
  `engine.start_session(SessionMode.GUESS)`, seeds `history = [session]`.
  Raises `KeyError` (mapped to 400 by the server) for an unknown mode.
- `undo`: pops the last history entry if `len(history) > 1`; no-op (returns
  current state) if only the initial session remains — never leaves a
  session historyless.
- `answer`: `engine.apply_answer(...)`, appends to history.
- Unknown `session_id` on any method raises `KeyError`, mapped to 404 by the
  server.
- `candidate_cells`: `{"object_id": ..., "cells": {attr_id: debugger.explain_cell(object_id, attr_id) for attr_id in session.answers}}`.

**State dict shape** (returned by `create`/`state`/`answer`/`undo`):

```jsonc
{
  "session_id": "…",
  "mode": "ddxplus",
  "answers": {"SEX": "F", "E_55": "yes"},          // insertion-ordered == trace
  "asked": ["SEX", "E_55"],
  "stopped": false,
  "stop_reason": "",
  "can_undo": true,
  "ranked": [{"object_id": "…", "name": "…", "score": 0.23}],   // top 10, engine.result + names
  "is_normalized": true,
  "next_question": {"attribute_id": "…", "prompt": "…", "value_space": ["yes","no"]},  // null if stopped
  "eligible_ranking": [                              // Debugger.explain_question_choice, decorated
    {"attribute_id": "…", "prompt": "…", "information_gain": 0.041, "chosen": true}
  ],
  "ineligible": [
    {"attribute_id": "…", "prompt": "…",
     "reasons": [{"attribute_id": "SEX", "expected": ["F"], "actual": "M"}]}
  ]
}
```

`reasons` is the list of `UnmetClause` (see `gating_explain.py`) serialized
as plain dicts.

`chosen` marks the entry matching `engine.select_question(session)` (or all
`false` if `next_question` is null). `ranked` caps at 10 entries — visualizing
49 DDXPlus bars is noise, not signal *(ponytail: hardcoded top-10, add a
query param if a real debugging need for more ever shows up)*.

### `kyh_debug/server.py`

Manual route dispatch in a `BaseHTTPRequestHandler` subclass (no framework —
5 routes doesn't need one):

```
POST /api/sessions              body {"mode": "demo"|"ddxplus"|"noisy_or"}
GET  /api/sessions/{id}
POST /api/sessions/{id}/answer  body {"attribute_id": "…", "answer": "…"}
POST /api/sessions/{id}/undo
GET  /api/sessions/{id}/candidate/{object_id}
GET  /  and any other path      -> serve kyh_debug/static/* (index.html for "/")
```

JSON error body on failure: `{"error": "<message>"}` with status 400
(bad/missing body field, unknown mode) or 404 (unknown session_id / unknown
object_id). Uncaught exceptions are a 500 with the exception message — this
is a local debug tool, not a hardened service; no need to hide internals.

`main(argv=None)` — argparse `--port` (default `8765`), `--no-open`
(suppress the automatic `webbrowser.open`). Registered as the `kyh-debug`
console script in `pyproject.toml`.

### `kyh_debug/static/{index.html,style.css,app.js}`

Single page, vanilla JS, `fetch`-based. No build step. Layout:

- **Top:** mode picker (radio: full/ddxplus/noisy_or) + "Start" button.
- **Left panel:** ranked candidates as horizontal `<div>` bars (width % =
  score), click a candidate to open the evidence drill-down (raw cell
  counts/provenance table from `/candidate/{id}`).
- **Center:** current question with its answer buttons (reuses the value
  space returned in `next_question`); an **Undo** button (disabled when
  `can_undo` is false).
- **Right panel, two collapsible sections:** "Question ranking" (the full
  `eligible_ranking` table, chosen row highlighted) and "Why not eligible"
  (the `ineligible` list with reasons).
- **Bottom:** trace log — one line per `asked` entry in order
  (`attribute_id: answer`), i.e. `answers` rendered in insertion order.

Every user action (start / answer / undo / click-candidate) does one
`fetch`, replaces the in-memory JS state object with the response, and
re-renders the whole page from it — no diffing, keeping the frontend logic
trivial. Two small pieces of UI-only state are *not* thrown away across a
re-render (they don't come from the server and a naive full rebuild would
silently reset them, which is the real UX cost of this approach): the right
panel's scroll offset, and each collapsible section's open/closed flag.
Both are captured into plain JS variables just before rebuilding the DOM and
reapplied just after — a two-line save/restore around the render call, not
a DOM-diffing engine. If more transient UI state accumulates later
(unlikely for a debug tool this small), promote to a proper virtual-DOM
approach then; not needed for this slice's surface.

## Data flow

```
browser -> POST/GET kyh_debug/server.py -> SessionManager -> InferenceEngine/Debugger (kym, unmodified)
                                                           -> kyh_triage.context.build_context (existing app logic)
                                                           -> kyh_debug.gating_explain (new, app-layer only)
```

No new data ever crosses into `kym/`; all new code either calls existing
public `kym` interfaces or reads existing public dataclass fields
(`Attribute.precondition`, `Predicate.clauses`, `Session.answers`).
`BeliefState` is never read directly — only via `kernel.summarize` /
`information_gain` / `result`, exactly as `Debugger` already does.

## Error handling

- Server-level: malformed JSON body / missing required field → 400;
  unknown `session_id` or `object_id` → 404; unknown `mode` → 400. All as
  `{"error": "..."}`.
- `SessionManager.undo` on a session with no prior answer is a no-op, not
  an error (matches "can_undo: false" already telling the UI not to offer
  it).
- No auth, no HTTPS, no rate limiting — binds to `127.0.0.1` only, a local
  debug tool for one developer.

## Testing

- `tests/kyh_triage/test_context.py`: `build_context` returns the right
  kernel type per mode, and matches the shapes `cli.py` already relied on
  (store has objects, engine callable).
- `tests/kyh_debug/test_gating_explain.py`: attribute with no precondition
  → `[]`; unmet SEX clause → one reason string; unmet multi-clause
  precondition (SEX + antecedent gate) → one reason per failing clause;
  all clauses satisfied → `[]`.
- `tests/kyh_debug/test_sessions.py`: `SessionManager` against the existing
  `_toy_store`-style fixture (small `InMemoryStore` + `NaiveBayesKernel`,
  built directly, not via `build_context`, to keep the test fast and
  independent of DDXPlus data) — create/state/answer/undo/candidate_cells,
  including unknown-id → `KeyError`, undo-with-no-history → no-op.
- `tests/kyh_debug/test_server.py`: one smoke test — start the server on an
  ephemeral port in a background thread, hit each of the 5 routes once
  plus `/` for static serving, assert 200s and expected JSON keys. No
  browser automation.

No dependency-guard test for `kyh_debug/`: that restricted-import pattern
(`tests/kym_kernels/*/test_dependency.py`) exists only for `kym_kernels/`,
which must import solely from `kym`. `kyh_debug` is an app like
`kyh_triage` — apps may freely import any public `kym`/`kym_kernels`/other
app surface (architecture.md's one-way apps → kernels → core rule has no
restriction *among* apps).

## Out of scope (explicitly deferred)

- Multi-user / concurrent sessions beyond simple thread-safety.
- Persisting sessions across server restarts.
- Any visualization requiring a charting dependency (all charts are plain
  CSS bars).
- Editing/replaying a previously recorded (non-live) trace — deferred per
  the interaction-mode decision (live-only for this slice).
- HPO (Part C of the earlier combined domain/kernel/HPO spec) — unrelated,
  not touched by this slice.
