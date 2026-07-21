# kym toy proof — Design Spec (Milestone 1.7)

## Goal

Close Phase 1 with two things: (A) the six **behavioral exit-criteria tests** that prove the core
works end-to-end (the real "stable" gate from `roadmap.md`), and (B) two runnable **demo scripts**
that exercise the full stack — a non-interactive smoke run and an interactive TUI where a human
plays a guessing session. This milestone proves the existing core; it adds **no new core code**
and changes no `kym/` signature.

## Scope

Three deliverables:

1. **`tests/behavior/`** — six behavioral tests (one per roadmap exit-criterion bullet).
2. **`scripts/toy_seed.py`** — non-interactive smoke run: programmatic oracle, prints a transcript,
   verifies every object converges, exits non-zero on failure. CI/headless-friendly.
3. **`scripts/play.py`** — interactive demo TUI: a human answers questions; live top-k view with a
   bar-chart table; redraw after each answer.

All three are **outside `kym/`** (tests/ and scripts/), so they may do I/O and print. They import
*from* `kym/` only (dependency direction `apps → core`, invariant 2). No `kym/` file is modified.

## Decisions (locked via user review)

- **Bar chart:** horizontal bars inside a table — one row per candidate, bar grows rightward,
  scaled relative to the current top score (leader fills the bar column) with a numeric `score`
  column showing the true belief.
- **Scripts:** BOTH — `scripts/toy_seed.py` (non-interactive smoke) AND `scripts/play.py`
  (interactive TUI). Not merged.
- **Rendering:** pure stdlib. ANSI clear + cursor-home to redraw, Unicode block chars (`█`) for
  bars, `input()` to read answers. **No new dependency** (`dependencies = []` stays).

## Toy dataset (scripts only)

A themed "guess the animal" set — intuitive for a human watching the demo. Six objects, six
binary attributes, each object a unique signature (so the kernel can discriminate and converge):

- **Objects:** cat, dog, salmon, eagle, snake, bee
- **Attributes** (value_space `["yes", "no"]` each): `has_fur`, `lays_eggs`, `can_fly`,
  `lives_in_water`, `barks`, `has_feathers`
- **Cells:** each object's cell per attribute is peaked at its true value, e.g.
  `cat × has_fur = {"yes": 9.0, "no": 1.0}`. Signatures:

| obj    | fur | eggs | fly | water | barks | feathers |
|--------|-----|------|-----|-------|-------|----------|
| cat    | y   | n    | n   | n     | n     | n        |
| dog    | y   | n    | n   | n     | y     | n        |
| salmon | n   | y    | n   | y     | n     | n        |
| eagle  | n   | y    | y   | n     | n     | y        |
| snake  | n   | y    | n   | n     | n     | n        |
| bee    | n   | y    | y   | n     | n     | n        |

Every row is unique. Defined once in **`scripts/_toy.py`** (`build_toy_store() -> InMemoryStore`,
plus `ANIMALS`, `ATTRIBUTES` constants); imported by both scripts. Running
`uv run python scripts/toy_seed.py` puts `scripts/` on `sys.path[0]`, so
`from _toy import build_toy_store` resolves without a package.

Behavioral **tests** define their own smaller, abstract, scenario-tailored stores inline (matching
the repo's existing per-file `_store()` helper pattern) — no shared fixture module, no coupling
between `tests/` and `scripts/`.

## `scripts/toy_seed.py` (non-interactive smoke)

```
build_toy_store() → store
kernel, engine (standard wiring)
for target in ANIMALS:
    session = engine.start_session(GUESS)
    steps = 0
    while not should_stop(session):
        q = select_question(session)
        answer = oracle(target, q)      # cell argmax of target × q
        session = apply_answer(session, q.id, answer)
        steps += 1
    result = engine.result(session)
    converged = (result.ranked[0].object_id == target)
    print transcript line: target, steps, top guess, converged?
exit 0 if all converged else 1
```

**Oracle:** `oracle(target_id, attribute) -> str` returns the value with the highest stored count
in `target`'s cell for that attribute (the "true" answer); ties break to the first in value_space.
This is the programmatic respondent that makes the smoke run fully automatic and deterministic.

## `scripts/play.py` (interactive TUI)

Pure-stdlib redraw loop. On each turn:

1. **Clear screen** (`\033[2J\033[H`) and reprint the full frame.
2. **Top-k table** — `engine.result(session).ranked`, top `k` (default 5), rendered as:

```
 TOP CANDIDATES                        question #3
 #  obj      score  belief
 1  cat      0.71   ████████████████████████████████
 2  dog      0.18   ████████
 3  snake    0.05   ██
 4  bee      0.03   █
 5  eagle    0.02   █
```

   Bar width = `round((score / top_score) * BAR_WIDTH)` with `BAR_WIDTH = 32`; the numeric `score`
   column shows true belief. Header shows the question count.

3. **Question** — `engine.select_question(session)`. If `None` (no eligible), show
   "No more questions." and stop.

```
 Q: Does it lay eggs?
   [1] yes        [2] no        [3] not_applicable
   [q] quit
 > █
```

   Choices enumerate the attribute's `value_space`; `[q]` abandons the session.

4. **Read input** — a line from `input()`:
   - `"q"` → print final result, exit.
   - integer in `1..len(value_space)` → map to `value_space[n-1]`, `apply_answer`, redraw.
   - anything else → re-print the same frame with an "invalid choice" hint, re-prompt (loop).

5. **Stop** — after each `apply_answer`, check `engine.should_stop(session)`. If stopped, render the
   final top-k table plus a result line:
   `Result: <reason> (confident | exhausted | max_questions) — top guess: <obj> (<score>)`, then exit.

`k` (top-k count) is a constant `TOP_K = 5`. No CLI args in Phase 1 (YAGNI).

## `tests/behavior/` (the exit criteria)

Six tests, one file each, grouped so `pytest tests/behavior/` = "are Phase 1 exit criteria met?":

1. **`test_convergence.py`** — 4–6 object discriminating store; drive the loop with an oracle;
   assert `should_stop` fires within a sensible budget (≤ number of attributes) and
   `result.ranked[0].object_id` is the oracle's target.
2. **`test_fault_tolerance.py`** — same store; inject ONE deliberately-wrong answer on a chosen
   question; assert the correct object is **not hard-eliminated** (still positive belief, finishes
   as a top candidate) — proving invariant 4 holds under a wrong answer mid-session.
3. **`test_learning_sharpens_target_cell.py`** — seed a near-uniform target cell (IG≈0); record its
   `kernel.information_gain`; play several sessions via `Learner.record_session` with consistent
   oracle answers targeting that object; assert IG afterward is measurably higher (the cell
   sharpened).
4. **`test_gating_never_selects_before_precondition.py`** — store with a gated attribute
   (precondition on a gate attribute); drive the loop; assert `select_question` never returns the
   gated attribute while the gate is unanswered, and that it *can* be selected once the gate answer
   lands in `session.answers`.
5. **`test_ambiguity_flags_bimodal_cell.py`** — seed a high-count bimodal cell; assert
   `AmbiguityDetector` flags it (returns the ambiguous attribute + ≥2 ambiguous values), distinct
   from an unobserved cell which is not flagged.
6. **`test_seam_parity_reference_kernel.py`** — define a trivial `ReferenceKernel` **inside the test
   file** (uniform belief, `information_gain` always 0.0, `result` uniform, `is_conclusive` always
   `(False, "")`, `summarize` `{}`); build the engine with it; run a full session; assert it
   completes (exhausts), `result.ranked` contains all candidates, and two independent runs are
   identical (determinism) — proving the seam swaps cleanly. The reference kernel lives in the
   test, **never** in `kym/` (invariant 2: core imports no kernel but the default).

## Invariants

- These deliverables live outside `kym/`, so the **no-I/O / no-print** purity rule does not apply
  to them — but they must not cause any `kym/` file to gain I/O or printing.
- **BeliefState opacity (invariant 1):** the scripts/tests never read inside a `BeliefState`. The
  TUI reads belief only via `engine.result(session)` → `KernelResult.ranked` (already a plain
  structure). No grep of `session.belief.<attr>`.
- **Dependency direction (invariant 2):** scripts/tests import `kym.*` only; `kym/` imports
  nothing new.
- **Reference kernel stays in tests** (invariant 2).

## Pre-existing issue flagged, NOT fixed by this milestone

`pyproject.toml` line 9: `[project.scripts] kym = "kym.cli:main"` is **dangling** — `kym/cli.py`
does not exist, so `uv run kym` raises `ModuleNotFoundError`. Creating `kym/cli.py` to satisfy it
would **violate the purity invariant** (a CLI must print). This milestone deliberately does not
create `kym/cli.py` or touch the entry point. Recommended follow-up (out of scope here): remove the
dangling entry, or decide whether a non-core `kym` command is wanted and where its code lives.

## Tooling notes

- `testpaths = ["tests"]` (pyproject) → `tests/behavior/` is auto-collected; `scripts/` is not, so
  the scripts are never run as tests.
- The CI lint/type gate stays `ruff check kym tests` / `ty check kym` (per CLAUDE.md). `scripts/`
  is not in that gate; it will be written clean and manually `ruff`-checked during development
  (adding scripts to the gate is a separate one-line decision, not part of this milestone).
- No `__init__.py` under `tests/behavior/` (repo convention).

## Non-goals

- No new core code; no `kym/` signature changes; no new dependencies.
- No CLI flags/args on the scripts (YAGNI for Phase 1).
- No persistence/saving of sessions; no multi-session learning in the interactive demo (learning is
  exercised by the behavioral test, not the demo — keeps the demo focused on inference).
- No fix to the dangling `kym.cli:main` entry (flagged above).
