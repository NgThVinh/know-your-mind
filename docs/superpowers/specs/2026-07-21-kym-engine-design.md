# Milestone 1.4 — Engine (`kym/engine`)

**Date:** 2026-07-21
**Phase:** 1 (stabilize the core)
**Increment:** Milestone 1.4 — `InferenceEngine`, `Session`, `GatingPolicy`/`PreconditionGating`, plus a
required rewrite of Milestone 1.0's `Predicate` to match the current spec
**Status:** approved, pending implementation plan

This spec is the operational scope for this increment. It does not restate
`overview.md` / `architecture.md` / `roadmap.md` — it records the resolutions
this milestone needed and the scope boundary. Where this spec is silent,
`architecture.md` is authoritative.

## Context

Milestone 1.3 (NaiveBayesKernel + Dirichlet-smoothed Cell.mean + the amended
InferenceKernel ABC) is complete on `main` (commit `e63f202`, 80/80 tests
passing). The kernel seam and a working default kernel now exist; the engine
is the kernel-agnostic orchestrator that drives the ask→answer→update→stop
loop over them. `architecture.md` §5/§5.1 specifies the engine in detail
(Session shape, session loop, stop-ownership split); §11 specifies
`EngineConfig`, `GatingPolicy`/`PreconditionGating`, and confirms
`SessionMode` as an enum alongside the existing `AttributeKind`.

## Scope — three parts

**Part 0 — rewrite `Predicate` to match the doc (reopens Milestone 1.0).**
`architecture.md` §2 and §11 now specify `Predicate` as a declarative data
structure with `clauses: list[tuple[str, set[str]]]` (an AND of
`(attribute_id, allowed_values)`) and `evaluate(self, answers) -> bool`, NOT
the polymorphic ABC-with-subclasses shape Milestone 1.0 shipped (`Predicate`
ABC + `AnswerEquals`). The engine's `PreconditionGating` (Part A) consumes
`Predicate.evaluate`, so this mismatch must resolve here, not be deferred.
The user directed: align the code with the documentation — drop the ABC and
all subclasses, make `Predicate` the pure data structure the doc describes.

**Part A — gating (`kym/engine/gating.py`).** `GatingPolicy(ABC)` with
`is_eligible(attribute, answers) -> bool`; `PreconditionGating(GatingPolicy)`
(the default) — `attribute.precondition is None or
attribute.precondition.evaluate(answers)`.

**Part B — engine core + config.** `EngineConfig` added to `kym/config.py`.
`SessionMode` added to `kym/model/enums.py`. `Session` and `InferenceEngine`
in `kym/engine/session.py` / `kym/engine/inference.py`, per `architecture.md`
§5/§5.1.

## Resolutions

Several points in `architecture.md` were silent or structurally underspecified
for this milestone. All resolved during design review:

1. **`Predicate` rewrite (resolution of the §2/§11 vs. shipped-code mismatch).**
   Drop the ABC and `AnswerEquals`. `Predicate` becomes a frozen dataclass:
   ```python
   @dataclass(frozen=True)
   class Predicate:
       clauses: list[tuple[str, set[str]]]   # AND of (attribute_id, allowed_values)
       def evaluate(self, answers: Mapping[str, str]) -> bool:
           # True iff every clause's attribute was answered with a value in its allowed set.
           # Empty clauses => always eligible (no precondition).
   ```
   `AnswerEquals("color", "red")` becomes `Predicate([("color", {"red"})])`.
   This reopens `kym/model/predicate.py`, `tests/model/test_predicate.py`,
   and `tests/model/test_attribute.py` (which constructs an `AnswerEquals`
   precondition). `Attribute.precondition: Predicate | None` is unchanged in
   type — only the construction pattern changes.

2. **Priors sourcing.** `kernel.init_belief(candidates, priors)` takes a
   single float per candidate, but two prior sources exist: `Object.prior_weight`
   (Milestone 1.0) and the sparse `Prior` dict from
   `KnowledgeStore.get_priors()` (Milestone 1.1). Resolution: the **engine
   resolves them in `start_session`** — for each candidate `o`, weight =
   `store.get_priors().get(o).weight` if `o` is in the priors dict, else
   `store.get_object(o).prior_weight`. This matches the spirit of the spec's
   existing note ("resolving the two prior sources is the engine's job").
   Single rule, no ambiguity for callers.

3. **`select_question` ties.** When multiple eligible attributes tie for the
   max `information_gain`, pick the **first in iteration order** (stable
   `max()` over the order `eligible_attributes` returns). No tie-break
   heuristics, no randomness — matches CLAUDE.md's determinism rule.

4. **`candidate_filter`.** `start_session(mode, candidate_filter: set[str] |
   None)` — when non-None, restricts the candidate set to that subset of
   `store.list_objects()` ids. Raises `ValueError` if the filter names an
   `object_id` not in the store's schema. The priors dict and the initial
   `live` set are both scoped to the filtered candidates.

5. **`select_question` returns `None` only when `eligible_attributes` is
   empty.** It never returns `None` due to tied IG (ties resolve to
   first-in-order, per resolution 3). This matches §5.1's session-loop
   diagram (`E -- none --> R`).

6. **`should_stop` composes three conditions** (the doc specifies the first
   two; the third comes from `EngineConfig.max_questions`):
   - `kernel.is_conclusive(belief)` → `(True, <kernel's reason>)`,
   - `not eligible_attributes(s)` → `(True, "exhausted")`,
   - `len(s.asked) >= config.max_questions` → `(True, "max_questions")` (only
     when `max_questions is not None`).
   - Otherwise `(False, "")`.

7. **`apply_answer` returns a NEW `Session`; never mutates `s` or `s.belief`.**
   Same determinism/no-hidden-state rule as the kernel (Milestone 1.3
   resolution 7). `Session` is a plain (mutable) dataclass internally but the
   engine treats it as logically immutable across `apply_answer` — every call
   returns a fresh `Session` with copied `answers`/`asked` dicts/sets and the
   new belief.

8. **`SessionMode` placement.** Per `architecture.md` §11, `SessionMode`
   (`GUESS | RECOMMEND | LEARN`) is an enum alongside the existing
   `AttributeKind` in `kym/model/enums.py`. Added there, not in the engine
   module. The engine accepts it but treats all three modes identically in
   1.4 — mode-specific behavior (LEARN scoring via `learn_injection_rate`)
   is out of scope (resolution of scope, below).

## Doc reconciliation

`architecture.md` §11's `PreconditionGating` pseudocode calls
`attribute.precondition.evaluate(answers)` — this already matches the
rewritten `Predicate` (Part 0), so no doc change is needed there. The §2
`Predicate` pseudocode already shows the `clauses`/`evaluate()` shape too.
So Part 0 brings the *code* in line with a doc that's already correct —
unlike Milestone 1.3 where the doc was the thing that drifted. No
`architecture.md` edit is part of this spec.

## Scope — files

| File | Contents |
|---|---|
| `kym/model/predicate.py` | **Rewritten** (Part 0): frozen dataclass `Predicate(clauses, evaluate)`; `AnswerEquals` and the ABC removed |
| `tests/model/test_predicate.py` | **Rewritten** (Part 0): clause-based tests (match, mismatch, absent, empty-clauses-always-eligible, multi-clause AND) |
| `tests/model/test_attribute.py` | **Modified** (Part 0): the `AnswerEquals(...)` precondition construction → `Predicate([...])` |
| `kym/model/enums.py` | **Modified** (Part B): add `SessionMode{GUESS, RECOMMEND, LEARN}` |
| `kym/config.py` | **Modified** (Part B): add `EngineConfig` (frozen dataclass: `max_questions: int \| None = None`, `learn_injection_rate: float = 0.0`) |
| `kym/engine/__init__.py` | **New** (Part B): subpackage marker |
| `kym/engine/gating.py` | **New** (Part A): `GatingPolicy(ABC)`, `PreconditionGating(GatingPolicy)` |
| `kym/engine/session.py` | **New** (Part B): `Session` dataclass |
| `kym/engine/inference.py` | **New** (Part B): `InferenceEngine` |
| `tests/engine/test_gating.py` | **New** (Part A): gating behavior |
| `tests/engine/test_inference.py` | **New** (Part B): engine integration, session loop, stop conditions, priors sourcing, determinism |

## Tests

**`test_predicate.py` (Part 0, rewritten):**
- Single clause match/mismatch/absent (the cases `AnswerEquals` covered before).
- Empty `clauses` ⇒ always `True` (no precondition).
- Multi-clause AND: `True` only when every clause is satisfied.

**`test_gating.py` (Part A, new):**
- `None` precondition ⇒ always eligible.
- A `Predicate` precondition ⇒ eligible iff `evaluate(answers)` is `True`.
- Already-asked attributes are excluded (this is engine logic, but the
  default `PreconditionGating` only checks `precondition`; the "already
  asked" filter is the engine's `eligible_attributes`, tested in
  `test_inference.py`).

**`test_inference.py` (Part B, new):**
- `start_session` builds the right candidate set (all objects, or the
  filtered subset).
- `candidate_filter` validation: unknown id ⇒ `ValueError`.
- **Priors sourcing** (resolution 2): an object with a `Prior` override uses
  the override's weight; an object without one uses `Object.prior_weight`.
- `eligible_attributes`: excludes asked attributes; respects preconditions.
- `select_question`: picks the max-IG eligible attribute; first-in-order on
  ties; `None` when none eligible.
- `apply_answer`: returns a NEW `Session`; input `Session` and its `belief`
  are unchanged; the new session's `answers`/`asked` reflect the answer.
- `should_stop`: `(True, "confident")` when kernel says conclusive;
  `(True, "exhausted")` when no eligible attributes; `(True, "max_questions")`
  when `max_questions` reached; `(False, "")` otherwise.
- **Full session loop integration**: on the 2-object store from Milestone
  1.3's tests, drive `start_session` → loop `select_question`/`apply_answer`
  → `should_stop`, assert it converges (stops) and `result` ranks the correct
  object first after a discriminating answer.
- **Determinism**: two sessions with the same store/kernel/answers produce
  identical beliefs and results.

## Invariants this milestone must hold (per `architecture.md` §8)

- **#1 (BeliefState opacity):** the engine NEVER reads inside a `BeliefState`.
  It holds `s.belief`, passes it to `kernel.update`/`information_gain`/
  `result`/`is_conclusive`/`advise_pruning`, and stores the returned belief.
  This is the milestone that first exercises invariant #1 in real code (the
  engine is the first non-kernel module to touch a belief) — a test or
  inspection must confirm the engine never accesses `belief.<anything>`.
- **#2 (dependency direction):** `kym/engine/*.py` imports `kym.model`,
  `kym.storage.base`, `kym.kernel.base` — no domain, no specific kernel
  (it holds an `InferenceKernel`, injected, never imports
  `NaiveBayesKernel`). `kym/model/predicate.py` (Part 0) still imports only
  stdlib (`collections.abc`, `dataclasses`).
- **#3, #4, #5, #6:** not modified at this layer (no new storage writes, no
  candidate elimination logic, no storage changes, no provenance logic). The
  engine relies on the kernel's existing #4 guarantees.

## Out of scope this increment

`record_session`/`kym/learning/` (Milestone 1.5), `kym/debug/` (1.6,
`summarize`'s first caller), toy proof (1.7), and **LEARN-mode behavior**:
`EngineConfig.learn_injection_rate` exists (the field is frozen into the
config per §11) but stays `0.0`/unused in 1.4 — LEARN scoring and the
`SessionMode.LEARN` branch's actual behavior is a later concern. No domain
vocabulary in `kym/`.

## Exit for this increment

`uv run pytest` green. Baseline is 80 (Milestones 1.0–1.3). Part 0 rewrites
`test_predicate.py` (3 existing `AnswerEquals` tests → ~5 clause-based tests,
net +~2). Part A adds `test_gating.py` (~4 tests). Part B adds
`test_inference.py` (~12 tests). Expected total: ~98 (the implementer confirms
the exact count — the point is "all passing, 0 failed"). `uv run ruff check
kym tests` clean, `uv run ty check kym` clean. The engine must never read
inside a `BeliefState` (invariant #1 — its first real test).

## Note on `__init__.py` re-exports

Consistent with the project's existing convention (established in Milestones
1.0–1.3, confirmed during the 1.2 final review): package `__init__.py` files
are docstring-only and do NOT re-export their public types via `__all__` or
explicit imports. Callers import from the submodule directly
(`from kym.engine.inference import InferenceEngine`). This spec follows that
convention — `kym/engine/__init__.py` will be docstring-only, no re-exports.
