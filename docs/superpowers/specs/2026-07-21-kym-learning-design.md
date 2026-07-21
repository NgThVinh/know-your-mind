# Milestone 1.5 — Learning (`kym/learning`)

**Date:** 2026-07-21
**Phase:** 1 (stabilize the core)
**Increment:** Milestone 1.5 — `Learner`, `LearningPolicy`, `AmbiguityDetector`, plus
`kym/types.py` (`SessionOutcome`) and `OutcomeStatus` in `kym/model/enums.py`
**Status:** approved, pending implementation plan

This spec is the operational scope for this increment. It does not restate
`overview.md` / `architecture.md` / `roadmap.md` — it records the resolutions
this milestone needed and the scope boundary. Where this spec is silent,
`architecture.md` is authoritative.

## Context

Milestone 1.4 (Engine: `InferenceEngine`, `Session`, `GatingPolicy`, the
rewritten declarative `Predicate`) is complete on `main` (commit `504bbe2`,
101/101 tests passing). `architecture.md` §6 specifies `Learner`,
`LearningPolicy`, `AmbiguityDetector` at the pseudocode level; §10 specifies
`SeedSource`/`SeedRecord` (already fully pinned, no gaps); §11 specifies
`OutcomeStatus`/`SessionOutcome`. This milestone has more genuine mechanical
gaps than 1.0–1.4 — the doc pins shapes but several real mechanics
(dedup storage, the policy gate's actual decision procedure, ambiguity's
concrete threshold, and a decay-interaction bug in `retract_source`) were
undefined or wrong until resolved here.

## Resolutions

1. **`LearningPolicy`'s gate mechanism.** No `is_gameplay` flag exists on
   `update_cell`'s signature — the source tag alone drives the distinction.
   `LearningPolicy` gains one method: `may_write(cell: Cell, attribute:
   Attribute, source: str) -> bool`. A write is blocked iff:
   - **(a) Locked-cell block:** the cell already carries a `Provenance` entry
     whose `source` is in `policy.locked_sources`, AND this write's own
     `source` is *not itself* in `locked_sources`. A locked source may keep
     updating its own claim (re-seeding, corrections); nothing else may dilute
     it once locked.
   - **(b) Kind restriction:** `policy.gameplay_writable_kinds is not None`
     AND `source not in policy.locked_sources` AND `attribute.kind not in
     policy.gameplay_writable_kinds`.
   - Otherwise, the write is allowed.

2. **Dedup is per-cell, scanning the cell's own provenance.** `update_cell`
   with a given `obs_id` is a no-op if `obs_id is not None` and any existing
   `Provenance` entry on that `(object_id, attribute_id)` cell has a matching
   `obs_id`. No new index — a given `obs_id` only ever targets one cell by
   construction (one `SeedRecord` or one session-turn answer is about one
   specific attribute).

3. **`retract_source` scope: full store scan.** For every `(object_id,
   attribute_id)` pair from `store.list_objects() × store.list_attributes()`,
   read the cell; if it has any `Provenance` entries from `source`, correct
   them (resolution 7, below) and `put_cell`. Cells with no matching
   provenance are skipped entirely (no read-then-no-op write). O(objects ×
   attributes) — correct and simple; Phase 1's toy-scale stores make this the
   right tradeoff over building a source-index now.

4. **`AmbiguityDetector`'s concrete definition.** Two new tunable constants
   in `kym/learning/ambiguity.py`, styled like `Cell.state()`'s
   `NA_DOMINANCE`/`MIN_CONFIDENCE_OBSERVED` (a `# ponytail:` comment, tunable,
   revisit later): `MIN_CONFIDENCE_FOR_AMBIGUITY` (a confidence floor — enough
   evidence to trust the shape, not noise) and `AMBIGUITY_MEAN_THRESHOLD` (the
   per-value mean floor). `detect(attribute_id) -> list[str]` returns every
   `object_id` from `store.cells_for_attribute(attribute_id)` whose cell has
   `confidence() >= MIN_CONFIDENCE_FOR_AMBIGUITY` AND at least two distinct
   values each with `mean(v) >= AMBIGUITY_MEAN_THRESHOLD`.

5. **`record_session` wiring, and the `SessionOutcome` correction.** The
   original doc's `SessionOutcome.actual_object_id` (required only for
   `CORRECTED`) would force `record_session` to resolve "the top-ranked
   object" for `CONFIRMED`/`ACCEPTED` by reading `session.belief` — a direct
   invariant-#1 (BeliefState opacity) violation, since `Learner` has no
   kernel to interpret it through. **Corrected contract:** `SessionOutcome`'s
   field is renamed `target_object_id: str | None = None` and is **required**
   for `CONFIRMED`, `CORRECTED`, and `ACCEPTED` (validated in
   `__post_init__`, raising `ValueError` if missing) — the *caller*, who
   already holds the `KernelResult` from `engine.result(session)`, resolves
   the target object and passes it in. `Learner` never needs a kernel.
   `record_session(session, outcome)`:
   - `ABANDONED` → no-op, no `update_cell` calls.
   - Otherwise, for each `(attribute_id, answer)` in `session.answers`:
     `update_cell(outcome.target_object_id, attribute_id, answer, weight=1.0,
     source="gameplay", obs_id=f"session:{id(session)}:{attribute_id}")`.

6. **γ forgetting is applied unconditionally via `attribute.gamma`, no
   kind-based branching in `Learner`.** `update_cell` always computes
   `counts = {v: c * attribute.gamma for v, c in counts.items()}` before
   adding the new weight. `attribute.gamma` (a field on `Attribute` since
   Milestone 1.0) is the actual per-attribute forgetting rate; `gamma=1.0`
   for `OBJECTIVE`-kind attributes is a modeling convention the domain/seed
   layer establishes (Phase 2), not something `Learner` special-cases by
   `AttributeKind`. One code path.

7. **`retract_source` must correct for accumulated decay — the entry's raw
   `weight` is NOT its current contribution to `counts` (found during design
   review, corrects the original §6 pseudocode's naive "subtract weight"
   read).** Because γ-forgetting multiplies the *whole* cell on every write,
   an older `Provenance` entry's effective contribution to today's `counts`
   has been decayed by every write that happened after it. For a cell with
   `N = len(cell.provenance)` total entries (append-ordered), the entry at
   0-indexed position `i` has been decayed by `(N - 1 - i)` subsequent writes
   (dedup'd/policy-blocked writes append nothing and decay nothing, so
   position count and writes-since count are the same number). Its current
   embedded contribution is:
   ```
   effective_weight_i = provenance[i].weight * attribute.gamma ** (N - 1 - i)
   ```
   `retract_source` must subtract `effective_weight_i` from
   `counts[provenance[i].value]`, not the raw `provenance[i].weight`. This
   formula collapses correctly for `gamma == 1.0` (`effective_weight_i ==
   weight_i` — the OBJECTIVE case needs no special-casing) and is exact
   regardless of how many other sources' writes interleaved with the
   retracted source's writes (only γ and position matter, not which source
   did each intervening write). Subtracting only the retracted entries'
   effective contributions leaves every surviving entry's own embedded
   contribution exactly as correct as it was — no renormalization needed for
   survivors. This lives as a private helper in `kym/learning/learner.py`
   (Learner-owned math over `Cell`'s already-public `counts`/`provenance`),
   NOT as a new method on `Cell` (Milestone 1.0, frozen; this is a
   Milestone-1.5 concern).

8. **`seed(source: SeedSource, default_weight=1.0)` scope.** Only the
   `Learner.seed` method itself (per §10's already-pinned canonical path —
   iterate `source.iter_records()`, call `update_cell` per record). No
   concrete `SeedSource` is built in this milestone — none exists in Phase 1
   (HPO/DDXPlus sources are Phase 2, domain-specific). `SeedSource`/
   `SeedRecord` themselves were already fully specified in §10 during an
   earlier milestone's design pass and need no rework here; `Learner.seed`
   simply accepts an injected `SeedSource` instance.

## Scope — files

| File | Contents |
|---|---|
| `kym/model/enums.py` | **Modified**: add `OutcomeStatus{CONFIRMED, CORRECTED, ACCEPTED, ABANDONED}` |
| `kym/types.py` | **New**: `SessionOutcome` frozen dataclass (`status: OutcomeStatus`, `target_object_id: str \| None = None`, `__post_init__` validation) |
| `kym/learning/__init__.py` | **New**: subpackage marker, docstring-only |
| `kym/learning/policy.py` | **New**: `LearningPolicy` (`locked_sources`, `gameplay_writable_kinds`, `may_write`) |
| `kym/learning/learner.py` | **New**: `Learner` (`update_cell`, `record_session`, `retract_source`, `seed`) + private decay-correction helper |
| `kym/learning/ambiguity.py` | **New**: `AmbiguityDetector` |
| `tests/model/test_enums.py` | **Modified**: add `OutcomeStatus` membership test |
| `tests/test_types.py` | **New**: `SessionOutcome` validation tests |
| `tests/learning/test_policy.py` | **New**: `may_write` gate behavior |
| `tests/learning/test_learner.py` | **New**: `update_cell`, `record_session`, `retract_source` (including the decay-correction case) |
| `tests/learning/test_ambiguity.py` | **New**: `AmbiguityDetector.detect` |

## Tests

**`test_enums.py` (modified):** `OutcomeStatus` has exactly the 4 members.

**`test_types.py` (new):** `SessionOutcome` constructs fine with
`target_object_id` for `CONFIRMED`/`CORRECTED`/`ACCEPTED`; raises `ValueError`
when `target_object_id` is `None` for those three statuses; `ABANDONED`
constructs fine with `target_object_id=None`.

**`test_policy.py` (new):**
- No lock, no kind restriction → always writable.
- Cell already has a locked-source entry → gameplay (non-locked source)
  blocked; the locked source itself can still write.
- `gameplay_writable_kinds` set → gameplay write to an excluded kind is
  blocked; a locked source's write to that kind is NOT blocked (kind
  restriction only applies when `source not in locked_sources`, per
  resolution 1).

**`test_learner.py` (new):**
- `update_cell` materializes an absent cell, appends provenance, applies γ.
- `update_cell` with a repeated `obs_id` on the same cell is a no-op (counts
  and provenance unchanged).
- `update_cell` blocked by policy: counts/provenance unchanged, no exception
  (silent skip, per §6's flowchart).
- γ forgetting: two writes with `gamma=0.5` — second write's counts show the
  first write's contribution decayed by 0.5, confirmed by exact arithmetic.
- `record_session`: `CONFIRMED`/`ACCEPTED`/`CORRECTED` each produce the
  expected `update_cell` calls (one per answered attribute, onto
  `target_object_id`); `ABANDONED` produces zero calls.
- `retract_source`, no decay (`gamma=1.0`): subtracts exactly the retracted
  source's weight, leaves other sources' contributions untouched.
- **`retract_source`, WITH decay (`gamma < 1.0`, resolution 7):** a cell
  written by source A, then source B, then source A again (3 writes,
  `gamma=0.5`) — retracting source A must subtract each of A's two entries'
  *decayed* contribution, not their raw weights; assert the exact resulting
  `counts` value against a hand-computed expectation, and assert source B's
  surviving entry's contribution is unchanged.

**`test_ambiguity.py` (new):**
- A high-confidence bimodal cell (two values both near 0.4-0.5,
  `confidence()` above the floor) → flagged.
- A converged cell (one value near 1.0) → not flagged.
- A low-confidence cell that LOOKS bimodal by ratio but has low absolute
  confidence → not flagged (confidence floor matters, not just the ratio).

## Invariants this milestone must hold (per `architecture.md` §8)

- **#1 (BeliefState opacity):** `Learner` has no kernel and never touches
  `session.belief` — `record_session` reads only `session.answers` (a plain
  `dict[str, str]`) and `outcome.target_object_id` (resolution 5 is what
  makes this possible).
- **#2 (dependency direction):** `kym/learning/*.py` imports `kym.model`,
  `kym.storage.base`, `kym.engine.session` (for the `Session` type
  `record_session` consumes), `kym.types` — no domain, no kernel.
- **#3 (counts, not parameterizations):** unaffected; `Learner` writes raw
  counts only.
- **#4 (never hard-eliminate):** unaffected; `Learner` writes counts, `Cell.mean`'s
  α-smoothing (Milestone 1.3) is what keeps the invariant, not `Learner`.
- **#5 (prior-on-read):** unaffected; `Learner` calls `store.get_cell`, which
  already never raises for cell absence.
- **#6 (provenance always):** THE defining invariant of this milestone —
  every `update_cell` call that actually writes (passes dedup and the policy
  gate) appends a `Provenance` entry. Enforced by construction in
  `update_cell`'s single write path.

## Out of scope this increment

Any concrete `SeedSource` (Phase 2's HPO/DDXPlus/GBD-VN sources), `kym/debug/`
(Milestone 1.6), toy proof (1.7), all domain work. No domain vocabulary in
`kym/`.

## Exit for this increment

`uv run pytest` green (full suite: 101 from Milestones 1.0–1.4, plus new
enums/types/learning tests), `uv run ruff check kym tests` clean, `uv run ty
check kym` clean. The decay-corrected `retract_source` test (the sharpest
correctness case in this milestone) must pass with exact arithmetic, not
approximate tolerances.
