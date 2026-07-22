# Know-Your-Health Triage — Walking Skeleton (Slice 1) — Design

**Date:** 2026-07-22
**Status:** Approved for planning
**Phase:** 2 (first slice)

## Summary

The first Phase-2 deliverable: a minimal, end-to-end health **triage** application built
entirely on top of the frozen `kym` core. It performs an emergency **red-flag pre-screen**,
then runs the core's belief-driven questioning over a small hand-curated set of common
conditions using the existing default `NaiveBayesKernel`, and returns a **non-diagnostic**
differential. It ships both a headless orchestrator (testable) and an interactive CLI.

This slice proves the "**add a domain**" extension path from `CLAUDE.md`: an app seeds a store,
chooses a kernel, and adds its own schema, safety, and phrasing — **without any change to
`kym/`**. It deliberately excludes real datasets, the heavy kernel, learning, NL, and web
(see Non-Goals).

## Goals

- A working triage session: pre-screen → questioning → framed differential, runnable from a CLI.
- An emergency pre-screen that **short-circuits to "seek care now"** the moment any red-flag
  symptom is reported, before any belief-driven questioning.
- **Non-diagnostic framing** on every output (start disclaimer, differential phrasing, escalation
  message).
- **Zero changes to `kym/`** — verified by a dependency-direction test.
- Same quality bar as Phase 1: `pytest` / `ruff` / `ty` clean.

## Non-Goals (explicitly deferred to later slices)

- Real datasets and `SeedSource` implementations (DDXPlus / HPO / GBD-VN).
- The `noisy_or` (QMR-DT) heavy kernel — this slice uses the in-core default kernel.
- Learning (`record_session`) and the clinical-cell learning lock — no learning happens here,
  so the lock is not needed yet. (Chosen scope: red-flag + framing only.)
- Vietnamese natural-language agent layer — all copy is English.
- Web front end.
- Rich demographics / `not_applicable` modeling.

## Architecture

Dependency direction is one-way, matching the core's rule (`overview.md`):

```
kyh_triage  (this app)   →   kym  (frozen core, unchanged)
```

`kyh_triage` imports only from `kym` and the Python standard library. The core never learns any
domain vocabulary and never learns the concept of "danger" — red-flag logic lives wholly in the
app.

### Package layout

```
kyh_triage/
  __init__.py
  schema.py     # hand-curated domain: conditions, symptoms, red-flags, gating; build_triage_store()
  redflags.py   # RedFlagScreen: pre-screen questions + escalation decision
  framing.py    # non-diagnostic copy: disclaimer, escalation message, differential phrasing
  triage.py     # TriageSession orchestration (headless, deterministic, testable)
  cli.py        # interactive CLI; run: uv run python -m kyh_triage.cli
tests/kyh_triage/
  __init__.py
  test_schema.py
  test_redflags.py
  test_framing.py
  test_triage.py        # behavior: escalation path + normal convergence path + gating
  test_dependency.py    # AST guard: kyh_triage imports only kym / stdlib
```

### Data flow

1. CLI (or a test) constructs the store via `schema.build_triage_store()` and wires the default
   kernel + engine (same construction pattern as `scripts/play.py`).
2. `TriageSession.run()`:
   a. **Pre-screen:** ask each `RedFlagScreen` question in order. First positive answer →
      return an `Escalation` result immediately; **no triage questions asked**.
   b. **Triage:** if all red-flags clear, start a `GUESS` session and run the standard core loop
      (`should_stop` / `select_question` / `apply_answer`) until stop.
   c. Return a `Differential` result (framed, non-diagnostic).
3. CLI renders the disclaimer, the pre-screen, the live top-k during triage, and the final framed
   result or escalation.

Answers are supplied by an injectable callable (`AnswerFn = Callable[[Question], str]`), so the
orchestrator is fully deterministic and testable; the CLI passes an interactive implementation.

## Domain content (`schema.py`)

All content is hand-curated for this slice (English ids). Provenance tag for all seeded cells:
`SEED:kyh_handcurated`.

### Conditions (objects)

Seven common, non-emergency conditions:

```
common_cold, influenza, covid19, allergic_rhinitis, migraine, tension_headache, gastroenteritis
```

Each is a `kym.model.object.Object(id=<id>, labels={"display": <human name>})`.

### Symptom attributes (the belief-driven question pool)

Binary `["yes", "no"]` unless noted. `kind=AttributeKind.OBJECTIVE` (default) throughout this
slice (no learning, so gamma is irrelevant).

```
fever, cough, sore_throat, runny_nose, sneezing, headache, body_aches,
fatigue, nausea, diarrhea, loss_of_smell, itchy_eyes, photophobia, abdominal_pain
```

Plus **one gated attribute** to exercise `PreconditionGating`:

```
cough_productive   value_space=["yes","no"]
    precondition = Predicate(clauses=[("cough", {"yes"})])
```

`cough_productive` is eligible only after `cough` is answered `"yes"`.

**Near-twin constraint (carried from the Phase-1 animal lesson).** Seed counts MUST be designed
so every pair of conditions differs on at least two discriminating symptoms; otherwise the
`SoftLikelihood` match/mismatch ceiling prevents the differential from ever crossing the
confidence threshold and sessions exhaust instead of concluding. The plan will hand-build a
truth-table-style matrix (condition × symptom → strong-yes / strong-no / weak) and derive counts
from it, then assert pairwise distinguishability in `test_schema.py`.

### Seed counts

Per (condition, symptom), a Dirichlet `kym.model.cell.Cell` with hand-curated counts, e.g.
strong-yes `{"yes": 45, "no": 5}`, strong-no `{"yes": 5, "no": 45}`, weak/uncertain
`{"yes": 25, "no": 25}`. `value_space=["yes","no"]`. Written via `store.put_cell(...)`.

`build_triage_store() -> InMemoryStore` returns the fully seeded store (objects + attributes +
cells), mirroring `scripts/_toy.py`'s `build_toy_store()`.

## Red-flag pre-screen (`redflags.py`)

Red-flag symptoms are a **gate, not evidence**: they are NOT attributes in the store and do not
feed the belief. They are a fixed, ordered app-level checklist.

```python
@dataclass(frozen=True)
class RedFlag:
    id: str
    question: str          # human-readable prompt
    danger_value: str      # the answer that triggers escalation (e.g. "yes")
    value_space: list[str] # e.g. ["yes", "no"]

@dataclass(frozen=True)
class Escalation:
    triggered_by: str      # RedFlag.id that fired
    message: str           # from framing.escalation_message()

class RedFlagScreen:
    def __init__(self, flags: list[RedFlag]) -> None: ...
    def run(self, answer_fn: AnswerFn) -> Escalation | None:
        # ask each flag in order; return Escalation on first danger_value; None if all clear
```

Fixed red-flag set for this slice:

```
chest_pain              "Are you having severe chest pain or pressure?"
difficulty_breathing    "Are you having difficulty breathing or shortness of breath?"
sudden_severe_headache  "Did a severe headache begin suddenly (worst of your life)?"
confusion               "Are you confused or is it hard to stay awake?"
stiff_neck_with_fever   "Do you have a stiff neck together with a fever?"
fainting                "Have you fainted or nearly fainted?"
uncontrolled_bleeding   "Do you have bleeding that will not stop?"
```

All are `["yes","no"]` with `danger_value="yes"`.

## Framing (`framing.py`)

Pure string builders — no I/O. Every user-facing result routes through here.

```python
DISCLAIMER: str
    # shown at session start and on the differential; non-diagnostic + not-a-substitute-for-care.

def escalation_message(flag_id: str) -> str
    # urgent, unambiguous: seek emergency care now; names why in plain language.

def format_differential(ranked: list[Candidate], display_names: dict[str, str]) -> str
    # "Based on your answers, these are possibilities to discuss with a clinician — not a
    #  diagnosis:" + top-k with relative likelihood + a "when to seek care" line.
```

Copy requirements (asserted by tests):

- The disclaimer and the differential both contain a non-diagnostic phrase (e.g. "not a
  diagnosis").
- The escalation message contains explicit seek-care language (e.g. "seek emergency care").

## Orchestration (`triage.py`)

```python
AnswerFn = Callable[[Question], str]   # Question is a small struct: id, prompt, value_space

@dataclass(frozen=True)
class Differential:
    ranked: list[Candidate]   # from kym KernelResult
    text: str                 # framing.format_differential(...)

@dataclass(frozen=True)
class TriageResult:
    escalation: Escalation | None
    differential: Differential | None
    questions_asked: int      # triage questions only (0 when escalated)

class TriageSession:
    def __init__(self, store, engine, screen: RedFlagScreen, display_names: dict[str,str]) -> None: ...
    def run(self, answer_fn: AnswerFn) -> TriageResult:
        # 1. escalation = screen.run(answer_fn); if escalation: return TriageResult(escalation, None, 0)
        # 2. session = engine.start_session(SessionMode.GUESS)
        # 3. loop: should_stop → select_question → answer_fn → apply_answer   (core API, as in play.py)
        # 4. differential = Differential(ranked=engine.result(session).ranked, text=format_differential(...))
        # 5. return TriageResult(None, differential, questions_asked)
```

Engine construction (in `cli.py` and test helpers), mirroring `scripts/play.py`:

```python
store  = build_triage_store()
config = NaiveBayesConfig(confidence_threshold=<tuned, e.g. 0.8>)
kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=config)
engine = InferenceEngine(store=store, kernel=kernel,
                         gating=PreconditionGating(), config=EngineConfig(max_questions=<cap>))
```

`confidence_threshold` and `max_questions` are tuned during implementation against the seeded
data (same tuning exercise as the toy demo); the final values are fixed in the plan, subject to:

- **`max_questions` is a safety net, not the primary stop.** Size it with headroom above the
  symptom pool (the pool is ~15 attributes incl. the gated one), because the near-twin constraint
  means the engine may need several differentiating questions, and hedged answers
  (`probably_yes` / `unknown` via `SoftLikelihood`) slow convergence further. Tuning MUST verify
  that a normal (non-hedged and lightly-hedged) session concludes on **confidence**, with the cap
  reached only as a fallback — a test asserts the cold-like patient stops via confidence, not the
  cap.

## CLI (`cli.py`)

Interactive, stdlib-only, styled after `scripts/play.py` (ANSI redraw, numbered choices,
live top-k during triage). Flow: print `DISCLAIMER` → run pre-screen questions → on escalation
print the escalation message and exit → otherwise run triage with a live top-k table → print the
framed differential. Run with `uv run python -m kyh_triage.cli`.

The CLI provides the interactive `answer_fn` passed to both `RedFlagScreen.run` and
`TriageSession.run`; three UX refinements live here (and only here — the orchestrator stays
deterministic and unaware of them):

- **Fat-finger confirmation on red flags.** When the user answers a red-flag question with its
  `danger_value`, the CLI re-prompts once ("You answered yes to <symptom> — is that correct?")
  before returning the answer. Only a confirmed danger answer is returned to the screen, so a
  mistyped keypress cannot lock the user out. The orchestrator's "first positive → escalate"
  contract is unchanged; it simply receives an intentional answer. (This confirmation is a CLI
  concern; headless/test `answer_fn`s do not perform it, keeping tests deterministic.)
- **Pinned disclaimer.** Because the CLI redraws with ANSI clear+home each loop, the `DISCLAIMER`
  is rendered as part of the redrawn top-of-screen header on every frame, so it stays visible
  throughout the session rather than scrolling out of view after the first screen.
- **Escalation output** routes through `framing.escalation_message(...)`; the differential through
  `framing.format_differential(...)` — the CLI adds no medical copy of its own.

## Testing

Behavior tests mirror the Phase-1 style (scripted answers, deterministic).

- **`test_triage.py`**
  - *Escalation:* an `answer_fn` that answers a red-flag with its danger value →
    `result.escalation is not None`, `result.differential is None`, `result.questions_asked == 0`.
  - *Convergence:* an `answer_fn` scripted as a cold-like patient (clears all red-flags) →
    escalation `None`, and the top differential candidate is a sensible condition (a stable,
    non-degenerate ranking; exact top asserted against the hand-curated truth table).
  - *Gating:* `cough_productive` is never selected before `cough` is answered `"yes"` (assert via
    the sequence of asked question ids, as `test_gating_never_selects_before_precondition.py` does).
- **`test_redflags.py`** — `RedFlagScreen.run` returns `Escalation` on the first danger answer and
  `None` when all clear; order is respected.
- **`test_framing.py`** — disclaimer + differential contain a non-diagnostic phrase; escalation
  message contains seek-care language.
- **`test_schema.py`** — `build_triage_store()` materializes every (condition, symptom) cell;
  pairwise distinguishability holds (every condition pair differs on ≥2 strong symptoms).
- **`test_dependency.py`** — AST-parse every `.py` under `kyh_triage/`; assert every `import` /
  `from ... import` names a module in `kym`, `kyh_triage`, or the standard library. This is the
  machine check that the core stays untouched and the dependency direction holds.

## Housekeeping (companion task in the plan)

Update `CLAUDE.md` and `docs/roadmap.md` to reflect that Phase 2 has started with this slice:
lift the "Phase 2 is OFF-LIMITS" clause, and record that `kyh_triage/` is now a sanctioned app
package (built on the frozen core, per the "add a domain" extension point). No change to the six
core invariants.

## Definition of Done

- Both paths — escalation and normal convergence — demonstrated by tests and a manual CLI run.
- `pytest`, `ruff check`, and `ty check` clean (core + `kyh_triage` + tests).
- `test_dependency.py` passes: `kyh_triage` imports only `kym` / stdlib; `kym/` is unchanged
  (verify `git diff` touches nothing under `kym/`).
- Docs (`CLAUDE.md`, `roadmap.md`) match the new reality.
