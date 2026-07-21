# kym/debug — Design Spec (Milestone 1.6)

## Goal

Ship `kym/debug`: a `Debugger` that turns opaque engine/kernel/store state into plain,
serializable dicts for human/tool inspection. Zero rendering, zero I/O — structured data only
(CLAUDE.md: "no printing anywhere in `kym/`; `debug/` returns structured data; it does not
render").

## Scope

Four methods on one class, per architecture.md §7:

- `explain_cell(object_id, attribute_id) -> dict`
- `explain_question_choice(session) -> list[dict]`
- `explain_result(session) -> dict`
- `snapshot(session) -> dict`

This closes the last core subsystem before Milestone 1.7 (toy proof). No new engine/kernel/model
surface is added — `Debugger` is a pure consumer of existing interfaces.

## Module layout

Per architecture.md §9 (`debug/ debugger.py snapshot.py`):

- **`kym/debug/snapshot.py`** — serialization helpers, no logic beyond dataclass → dict:
  - `cell_to_dict(cell: Cell) -> dict` — `{"counts", "mean", "confidence", "state", "provenance"}`
  - `provenance_to_dict(p: Provenance) -> dict` — `{"source", "value", "weight", "obs_id", "ts"}`
- **`kym/debug/debugger.py`** — the `Debugger` class, all four public methods.

Splitting this way means `explain_cell` and `snapshot`'s cell-serialization needs share one
implementation (DRY) instead of duplicating dict-construction in two places.

## `Debugger`

```python
class Debugger:
    def __init__(
        self,
        store: KnowledgeStore,
        kernel: InferenceKernel,
        engine: InferenceEngine,
    ) -> None: ...
```

Three constructor dependencies, matching architecture.md §1's `engine --> debug` edge and the
existing `model`/`storage`/`kernel/base` dependency allowance for `debug`:

- `store` — direct cell/attribute lookups (`explain_cell`).
- `kernel` — direct calls the engine doesn't expose per-attribute (`information_gain`,
  `summarize`).
- `engine` — reused for `eligible_attributes` and `result` instead of re-deriving gating logic
  inside `debug` (DRY; avoids a second, divergent implementation of "what's eligible right now").

### `explain_cell(object_id: str, attribute_id: str) -> dict`

```python
{
    "object_id": object_id,
    "attribute_id": attribute_id,
    "counts": dict(cell.counts),
    "mean": {v: cell.mean(v) for v in cell.value_space},
    "confidence": cell.confidence(),
    "state": cell.state().name,
    "provenance": [provenance_to_dict(p) for p in cell.provenance],
}
```

Fetches the cell via `store.get_cell(object_id, attribute_id)` — inherits prior-on-read
(invariant 5): an unmaterialized cell explains as the ignorance prior, not an error. Propagates
`KeyError` if `attribute_id` is unknown to the store (matches `get_cell`'s documented contract —
this is a schema error, not cell absence).

### `explain_question_choice(session: Session) -> list[dict]`

```python
[
    {"attribute_id": attr.id, "information_gain": kernel.information_gain(attr.id, session.belief)}
    for attr in engine.eligible_attributes(session)
]
```

Sorted descending by `information_gain` (most informative first) with ties broken by original
`eligible_attributes` order (Python's stable `sorted`) — this makes entry `[0]` the same attribute
`InferenceEngine.select_question` would pick, so the list doubles as "why this question, and what
were the runner-ups." Empty list if no attributes are eligible (mirrors
`eligible_attributes`/`select_question`'s own empty case — no special-casing needed).

### `explain_result(session: Session) -> dict`

```python
{
    "ranked": [{"object_id": c.object_id, "score": c.score} for c in result.ranked],
    "is_normalized": result.is_normalized,
    "meta": result.meta,
    "answers": dict(session.answers),
    "evidence": evidence,
}
```

where `result = engine.result(session)` and `evidence` is the **evidence trace**: for the
top-ranked candidate (`result.ranked[0].object_id` if `result.ranked` is non-empty), one
`explain_cell` entry per attribute already answered in this session:

```python
evidence = {
    attribute_id: explain_cell(top_candidate_id, attribute_id)
    for attribute_id in session.answers
}
```

If `result.ranked` is empty (no live candidates), `evidence` is `{}`. This definition is a
judgment call (architecture.md leaves "evidence trace" unspecified): it answers "why did the
winner win" using only storage reads for the winning object, never kernel/belief internals —
consistent with invariant 1. `meta` (kernel-defined free-form dict) is passed through unchanged;
`debug` does not interpret it.

### `snapshot(session: Session) -> dict`

```python
{
    "mode": session.mode.name,
    "answers": dict(session.answers),
    "asked": sorted(session.asked),
    "live": sorted(session.live),
    "belief": kernel.summarize(session.belief),
}
```

Fully serializable: no `Session`, no `BeliefState`, no `Attribute`/`Cell` objects anywhere in the
returned tree — only `str`, `float`, `bool`, `dict`, `list`. `belief` is obtained exclusively via
`kernel.summarize`, never by reading `session.belief`'s internals (invariant 1's whole reason for
existing as a kernel method).

## Invariants touched

- **Invariant 1 (BeliefState opacity):** `Debugger` never accesses `session.belief`'s attributes
  directly. The only two places belief-derived data appears are `kernel.summarize` (snapshot) and
  `kernel.information_gain`/`kernel.result` (already-existing seam methods, called with
  `session.belief` as an opaque argument). Verified by grep in review, same as engine/learning.
- **Invariant 5 (prior-on-read):** `explain_cell` never raises for cell absence; it explains the
  synthesized ignorance-prior cell.
- **Purity of the core:** all four methods return plain data; no `print`, no I/O, no logging.

## Error handling

- Unknown `attribute_id` in `explain_cell` → `KeyError` propagates from `store.get_cell`
  (consistent with the store's existing contract; not caught or wrapped).
- Unknown `object_id` in `explain_cell` → no error: `get_cell` doesn't validate `object_id`
  against the schema (an object can have a materialized cell without a matching `Object` record
  being required for a mean/counts read — same latitude `get_cell` already gives every other
  caller). Not `debug`'s job to add validation `storage/base.py` doesn't already require.
- Empty `ranked` in `explain_result` → `evidence = {}`, no exception.
- Empty `eligible_attributes` in `explain_question_choice` → `[]`, no exception.

## Testing

`tests/debug/test_debugger.py`, built on the existing `InMemoryStore` + `NaiveBayesKernel` +
`InferenceEngine` fixtures pattern used in `tests/engine/` and `tests/learning/`:

- `explain_cell`: unobserved cell → ignorance-prior shape (uniform `mean`, `confidence == 0`,
  `state == "unobserved"`, `provenance == []`); observed cell → exact counts/mean/confidence
  matching hand-computed Dirichlet values (same style as prior milestones' cell-math tests);
  unknown `attribute_id` → raises `KeyError`.
- `explain_question_choice`: descending-IG order; entry `[0]`'s `attribute_id` matches what
  `engine.select_question(session)` independently returns for the same session (cross-check, not
  a duplicate of engine's own IG tests); no eligible attributes → `[]`.
- `explain_result`: `ranked`/`is_normalized`/`meta` match `engine.result(session)` exactly;
  `evidence` keys equal `session.answers.keys()`; each `evidence[attr]` value equals
  `explain_cell(top_candidate, attr)` (cross-check against the same method, not re-derived);
  zero live candidates → `evidence == {}`.
- `snapshot`: full round-trip is JSON-serializable (`json.dumps(debugger.snapshot(session))`
  doesn't raise — the cheapest possible proof of "no opaque objects leaked"); `belief` key equals
  `kernel.summarize(session.belief)` exactly.
- Invariant-1 grep check: no occurrence of `session.belief.` or `.belief.` attribute access inside
  `kym/debug/` (same style of check used for `kym/engine/` and `kym/learning/`).

## Non-goals

- No new `InferenceEngine`/`InferenceKernel`/`KnowledgeStore` methods. `Debugger` is additive-only.
- No rendering, formatting, or CLI output — that's an app concern (Phase 2 or `scripts/`).
- No caching/memoization of repeated `explain_cell` calls — Phase 1 doesn't need it, and it would
  need cache-invalidation reasoning `debug/` has no business owning.
