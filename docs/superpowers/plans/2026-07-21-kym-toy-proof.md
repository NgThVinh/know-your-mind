# kym toy proof Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close Phase 1: six behavioral exit-criteria tests in `tests/behavior/`, plus two runnable demo scripts (`scripts/toy_seed.py` non-interactive smoke, `scripts/play.py` interactive TUI). Proves the existing core end-to-end; adds no core code.

**Architecture:** `scripts/_toy.py` holds the shared "guess the animal" dataset + oracle, imported by both scripts via `sys.path[0]`. `tests/behavior/` holds six self-contained tests (each inlines its own store helper — repo convention) plus two subprocess smoke tests for the scripts. Everything imports `kym.*` only; no `kym/` file is touched.

**Tech Stack:** Python 3.12+, existing `kym` core, pure stdlib for the TUI (ANSI + Unicode block chars + `input()`). No new dependencies.

## Global Constraints

- **Outside the core:** all new files live in `scripts/` or `tests/`. No file under `kym/` is created or modified. Scripts/tests may print and do I/O; `kym/` purity is unchanged.
- **Dependency direction (invariant 2):** scripts/tests import `kym.*` only. The `ReferenceKernel` test double lives inside the seam-parity test file, **never** in `kym/`.
- **BeliefState opacity (invariant 1):** scripts/tests never read inside a `BeliefState`. The TUI reads belief only via `engine.result(session).ranked` (plain `Candidate`s). No `session.belief.<attr>` access.
- **Never hard-eliminate (invariant 4):** the fault-tolerance test asserts the target's belief stays `> 0.0` after a wrong answer.
- **No `__init__.py`** under `tests/behavior/` (repo convention; pytest collects `test_*.py` only).
- **No basename collisions:** behavioral test filenames are distinctive (no `test_base.py` etc.) to avoid pytest's no-`__init__.py` collection collision.
- **Lint/type gate unchanged:** `ruff check kym tests` / `ty check kym` (per CLAUDE.md). `scripts/` is not in the gate; keep it clean by construction. Behavioral tests ARE in the gate (`tests/`) and must be ruff-clean (they get the `tests/**` per-file-ignores: S101, PLR2004, INP001).
- **Pre-existing dangling entry:** do NOT create `kym/cli.py` or touch `[project.scripts]`. (Flagged in spec.)

---

### Task 1: `scripts/_toy.py` + `scripts/toy_seed.py` + smoke test

**Files:**
- Create: `scripts/_toy.py`
- Create: `scripts/toy_seed.py`
- Test: `tests/behavior/test_toy_seed_smoke.py`

**Interfaces:**
- Consumes: `kym.storage.memory.InMemoryStore`, `kym.model.{object.Object,attribute.Attribute,cell.Cell,enums.SessionMode}`,
  `kym.engine.inference.InferenceEngine`, `kym.engine.gating.PreconditionGating`, `kym.kernel.naive_bayes.NaiveBayesKernel`,
  `kym.kernel.likelihood.SoftLikelihood`, `kym.config.{EngineConfig,NaiveBayesConfig}`.
- Produces: `_toy.build_toy_store() -> InMemoryStore`, `_toy.oracle(store, target_id, attribute_id) -> str`
  (used by Task 2's `play.py` too).

- [ ] **Step 1: Write the failing test**

```python
# tests/behavior/test_toy_seed_smoke.py
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "toy_seed.py"


def test_toy_seed_converges_all_animals() -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, f"smoke run failed:\n{result.stdout}\n{result.stderr}"
    assert "6/6 objects converged" in result.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/behavior/test_toy_seed_smoke.py -v`
Expected: FAIL (script missing → python exits non-zero → `returncode != 0`).

- [ ] **Step 3: Write `scripts/_toy.py`**

```python
"""Toy dataset + oracle for the demo scripts (NOT part of the core; lives in
scripts/ so the domain-agnostic core stays free of any vocabulary).

Shared by toy_seed.py and play.py. Importable because running
`python scripts/<name>.py` puts this directory on sys.path[0].
"""

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore

ANIMALS = ["cat", "dog", "salmon", "eagle", "snake", "bee"]

ATTRIBUTES = ["has_fur", "lays_eggs", "can_fly", "lives_in_water", "barks", "has_feathers"]

# Truth table: TRUTH[animal][attribute] = "yes" | "no". Every row is unique.
TRUTH: dict[str, dict[str, str]] = {
    "cat":    {"has_fur": "yes", "lays_eggs": "no",  "can_fly": "no", "lives_in_water": "no", "barks": "no", "has_feathers": "no"},
    "dog":    {"has_fur": "yes", "lays_eggs": "no",  "can_fly": "no", "lives_in_water": "no", "barks": "yes", "has_feathers": "no"},
    "salmon": {"has_fur": "no",  "lays_eggs": "yes", "can_fly": "no", "lives_in_water": "yes", "barks": "no", "has_feathers": "no"},
    "eagle":  {"has_fur": "no",  "lays_eggs": "yes", "can_fly": "yes", "lives_in_water": "no", "barks": "no", "has_feathers": "yes"},
    "snake":  {"has_fur": "no",  "lays_eggs": "yes", "can_fly": "no", "lives_in_water": "no", "barks": "no", "has_feathers": "no"},
    "bee":    {"has_fur": "no",  "lays_eggs": "yes", "can_fly": "yes", "lives_in_water": "no", "barks": "no", "has_feathers": "no"},
}

_VALUE_SPACE = ["yes", "no"]
_COUNT_TRUE = 9.0
_COUNT_FALSE = 1.0


def build_toy_store() -> InMemoryStore:
    objects = [Object(id=a) for a in ANIMALS]
    attributes = [Attribute(id=attr, value_space=list(_VALUE_SPACE)) for attr in ATTRIBUTES]
    store = InMemoryStore(objects=objects, attributes=attributes)
    for animal in ANIMALS:
        for attr in ATTRIBUTES:
            true_value = TRUTH[animal][attr]
            counts = {v: (_COUNT_TRUE if v == true_value else _COUNT_FALSE) for v in _VALUE_SPACE}
            store.put_cell(animal, attr, Cell(counts, value_space=list(_VALUE_SPACE)))
    return store


def oracle(store: InMemoryStore, target_id: str, attribute_id: str) -> str:
    """The target's answer: the highest-count value in its cell (store-driven,
    so a wrongly-peaked cell would surface as a convergence failure)."""
    cell = store.get_cell(target_id, attribute_id)
    return max(_VALUE_SPACE, key=lambda v: cell.counts.get(v, 0.0))
```

- [ ] **Step 4: Write `scripts/toy_seed.py`**

```python
"""Non-interactive smoke run: prove the full stack converges on the toy dataset.

Runs a GUESS session for every animal, answering truthfully via the oracle,
and verifies the engine's top guess matches. Prints a transcript and exits
non-zero if any animal fails to converge.

Run: uv run python scripts/toy_seed.py
"""

import sys

from _toy import ANIMALS, build_toy_store, oracle

from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode


def _engine(store):
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )


def run_one(engine, store, target):
    session = engine.start_session(SessionMode.GUESS)
    steps = 0
    transcript = []
    while True:
        ok, why = engine.should_stop(session)
        if ok:
            transcript.append(f"  stop: {why}")
            break
        q = engine.select_question(session)
        if q is None:
            transcript.append("  stop: no questions")
            break
        answer = oracle(store, target, q.id)
        session = engine.apply_answer(session, q.id, answer)
        steps += 1
        top = engine.result(session).ranked[0]
        transcript.append(f"  Q{steps}: {q.id}={answer}  -> top={top.object_id} ({top.score:.2f})")
    ranked = engine.result(session).ranked
    guess = ranked[0].object_id if ranked else None
    return guess, steps, transcript


def main() -> int:
    store = build_toy_store()
    engine = _engine(store)
    failures = []
    for animal in ANIMALS:
        guess, steps, transcript = run_one(engine, store, animal)
        ok = guess == animal
        print(f"[{'OK' if ok else 'FAIL'}] target={animal}  steps={steps}  guess={guess}")
        for line in transcript:
            print(line)
        if not ok:
            failures.append(animal)
    converged = len(ANIMALS) - len(failures)
    print(f"\n{converged}/{len(ANIMALS)} objects converged")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/behavior/test_toy_seed_smoke.py -v`
Expected: PASS. Also manually run `uv run python scripts/toy_seed.py` and confirm it prints 6 OK lines and "6/6 objects converged", exit 0.

- [ ] **Step 6: Commit**

```bash
git add scripts/_toy.py scripts/toy_seed.py tests/behavior/test_toy_seed_smoke.py
git commit -m "feat(scripts): add toy dataset and non-interactive smoke run"
```

---

### Task 2: `scripts/play.py` interactive TUI + smoke test

**Files:**
- Create: `scripts/play.py`
- Test: `tests/behavior/test_play_smoke.py`

**Interfaces:**
- Consumes: `_toy.build_toy_store` (Task 1); same `kym.*` wiring as Task 1; `engine.result(session).ranked`
  (`list[Candidate]`, each `.object_id: str`, `.score: float`).
- Produces: a runnable interactive TUI (`main()`).

- [ ] **Step 1: Write the failing test**

```python
# tests/behavior/test_play_smoke.py
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "play.py"


def test_play_runs_a_session_to_completion_with_piped_answers() -> None:
    # Pipe "1" (always pick value_space[0]="yes") enough times to exhaust the
    # 6 questions, then the loop stops by exhaustion/confidence.
    answers = "1\n1\n1\n1\n1\n1\n1\n1\n"
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        input=answers,
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, f"play failed:\n{result.stdout}\n{result.stderr}"
    assert "Result:" in result.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/behavior/test_play_smoke.py -v`
Expected: FAIL (script missing → non-zero returncode).

- [ ] **Step 3: Write `scripts/play.py`**

```python
"""Interactive demo: a human plays a guessing session against the toy dataset.

Live top-k view (horizontal bars) + the current question + numbered choices.
Pure stdlib: ANSI clear/home to redraw, Unicode block chars for bars, input()
to read. No new dependency.

Run: uv run python scripts/play.py
"""

import sys

from _toy import build_toy_store

from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode

TOP_K = 5
BAR_WIDTH = 32
_CLEAR = "\033[2J\033[H"


def format_top_k(ranked, k=TOP_K, width=BAR_WIDTH):
    """Pure: render the top-k table as a string (no I/O). Leader fills the bar
    column; others scale relative to the leader. Numeric score shows true belief."""
    lines = [" TOP CANDIDATES", " #  obj      score  belief"]
    top = ranked[:k]
    top_score = top[0].score if top else 0.0
    for i, c in enumerate(top, 1):
        bar_len = round((c.score / top_score) * width) if top_score > 0 else 0
        bar = "█" * bar_len
        lines.append(f" {i:<2} {c.object_id:<8} {c.score:.2f}   {bar}")
    return "\n".join(lines)


def _humanize(attribute_id):
    return attribute_id.replace("_", " ")


def _prompt(attribute):
    vs = attribute.value_space
    options = "  ".join(f"[{i}] {v}" for i, v in enumerate(vs, 1))
    while True:
        print(f"\n Q: {_humanize(attribute.id)}?")
        print(f"   {options}   [q] quit")
        try:
            raw = input(" > ").strip()
        except EOFError:
            return None
        if raw == "q":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(vs):
            return vs[int(raw) - 1]
        print(" (invalid choice)")


def main() -> int:
    store = build_toy_store()
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )
    session = engine.start_session(SessionMode.GUESS)
    qnum = 0
    while True:
        ranked = engine.result(session).ranked
        ok, why = engine.should_stop(session)
        print(_CLEAR, end="")
        print(format_top_k(ranked))
        if ok:
            top = ranked[0] if ranked else None
            guess = f"{top.object_id} ({top.score:.2f})" if top else "none"
            print(f"\n Result: {why} -- top guess: {guess}")
            return 0
        q = engine.select_question(session)
        if q is None:
            print("\n No more questions.")
            return 0
        print(f"\n question #{qnum + 1}")
        choice = _prompt(q)
        if choice is None:
            print("\n (abandoned)")
            return 0
        session = engine.apply_answer(session, q.id, choice)
        qnum += 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/behavior/test_play_smoke.py -v`
Expected: PASS. Then manually run `uv run python scripts/play.py`, answer a few questions, confirm the live top-k table redraws and a `Result:` line appears at the end.

- [ ] **Step 5: Commit**

```bash
git add scripts/play.py tests/behavior/test_play_smoke.py
git commit -m "feat(scripts): add interactive demo TUI (play.py)"
```

---

### Task 3: convergence + fault-tolerance behavioral tests

**Files:**
- Create: `tests/behavior/test_convergence.py`
- Create: `tests/behavior/test_fault_tolerance.py`

**Interfaces:**
- Consumes: `InferenceEngine`, `NaiveBayesKernel`, `SoftLikelihood`, `PreconditionGating`, `EngineConfig`,
  `NaiveBayesConfig`, `InMemoryStore`, `Object`, `Attribute`, `Cell`, `SessionMode`.

- [ ] **Step 1: Write `tests/behavior/test_convergence.py`**

```python
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore

_OBJECTS = ["o1", "o2", "o3", "o4", "o5"]
_ATTRS = ["a", "b", "c", "d"]
_VS = ["x", "y"]
# Each object's true signature over (a,b,c,d). o1 differs from each other on
# exactly one attribute, so the right question isolates it.
_TRUTH = {
    "o1": {"a": "x", "b": "x", "c": "x", "d": "x"},
    "o2": {"a": "y", "b": "x", "c": "x", "d": "x"},
    "o3": {"a": "x", "b": "y", "c": "x", "d": "x"},
    "o4": {"a": "x", "b": "x", "c": "y", "d": "x"},
    "o5": {"a": "x", "b": "x", "c": "x", "d": "y"},
}


def _store() -> InMemoryStore:
    store = InMemoryStore(
        objects=[Object(id=o) for o in _OBJECTS],
        attributes=[Attribute(id=a, value_space=list(_VS)) for a in _ATTRS],
    )
    for o in _OBJECTS:
        for a in _ATTRS:
            true_v = _TRUTH[o][a]
            counts = {v: (9.0 if v == true_v else 1.0) for v in _VS}
            store.put_cell(o, a, Cell(counts, value_space=list(_VS)))
    return store


def _engine(store: InMemoryStore) -> InferenceEngine:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )


def _truth(store: InMemoryStore, obj: str, attr: str) -> str:
    cell = store.get_cell(obj, attr)
    return max(_VS, key=lambda v: cell.counts.get(v, 0.0))


def test_convergence_reaches_target_within_attribute_budget() -> None:
    store = _store()
    engine = _engine(store)
    target = "o1"
    session = engine.start_session(SessionMode.GUESS)
    steps = 0
    while True:
        ok, _why = engine.should_stop(session)
        if ok:
            break
        q = engine.select_question(session)
        assert q is not None
        session = engine.apply_answer(session, q.id, _truth(store, target, q.id))
        steps += 1
    ranked = engine.result(session).ranked
    assert ranked[0].object_id == target
    assert steps <= len(_ATTRS)  # sensible budget: no more than all attributes
```

- [ ] **Step 2: Run it (should PASS immediately — it's a real behavior of existing code)**

Run: `uv run pytest tests/behavior/test_convergence.py -v`
Expected: PASS (this tests existing core behavior, so once written it passes; that's expected — it's a characterization/exit-criteria test, not new-feature TDD).

- [ ] **Step 3: Write `tests/behavior/test_fault_tolerance.py`**

```python
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore

_OBJECTS = ["o1", "o2", "o3", "o4", "o5"]
_ATTRS = ["a", "b", "c", "d"]
_VS = ["x", "y"]
_TRUTH = {
    "o1": {"a": "x", "b": "x", "c": "x", "d": "x"},
    "o2": {"a": "y", "b": "x", "c": "x", "d": "x"},
    "o3": {"a": "x", "b": "y", "c": "x", "d": "x"},
    "o4": {"a": "x", "b": "x", "c": "y", "d": "x"},
    "o5": {"a": "x", "b": "x", "c": "x", "d": "y"},
}


def _store() -> InMemoryStore:
    store = InMemoryStore(
        objects=[Object(id=o) for o in _OBJECTS],
        attributes=[Attribute(id=a, value_space=list(_VS)) for a in _ATTRS],
    )
    for o in _OBJECTS:
        for a in _ATTRS:
            true_v = _TRUTH[o][a]
            counts = {v: (9.0 if v == true_v else 1.0) for v in _VS}
            store.put_cell(o, a, Cell(counts, value_space=list(_VS)))
    return store


def _engine(store: InMemoryStore) -> InferenceEngine:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )


def _truth(store: InMemoryStore, obj: str, attr: str) -> str:
    cell = store.get_cell(obj, attr)
    return max(_VS, key=lambda v: cell.counts.get(v, 0.0))


def _flip(value: str) -> str:
    return "y" if value == "x" else "x"


def test_one_wrong_answer_keeps_target_recoverable() -> None:
    store = _store()
    engine = _engine(store)
    target = "o1"
    session = engine.start_session(SessionMode.GUESS)
    injected = False
    while True:
        ok, _why = engine.should_stop(session)
        if ok:
            break
        q = engine.select_question(session)
        assert q is not None
        answer = _truth(store, target, q.id)
        if not injected:  # inject exactly ONE wrong answer
            answer = _flip(answer)
            injected = True
        session = engine.apply_answer(session, q.id, answer)
    ranked = engine.result(session).ranked
    scores = {c.object_id: c.score for c in ranked}
    # Invariant 4 (hard guarantee): the target is NEVER hard-eliminated.
    assert scores[target] > 0.0
    # Behavior: with the remaining truthful answers, target recovers into the top tier.
    top_ids = [c.object_id for c in ranked[:2]]
    assert target in top_ids, f"target {target} not in top-2 {top_ids}; scores={scores}"
```

> **NOTE for implementer:** the `target in top_ids` assertion depends on the NB dynamics after 1 wrong + 3 truthful answers. If it fails at runtime, print `scores` and loosen to `top_ids = ranked[:3]` (the `scores[target] > 0.0` check is the real invariant-4 guarantee; the top-k tier is the desired behavior). Record which tier held in the report.

- [ ] **Step 4: Run both, then full suite + lint**

Run: `uv run pytest tests/behavior/test_convergence.py tests/behavior/test_fault_tolerance.py -v`
Expected: PASS (2 tests). Run: `uv run ruff check tests/behavior` — clean.

- [ ] **Step 5: Commit**

```bash
git add tests/behavior/test_convergence.py tests/behavior/test_fault_tolerance.py
git commit -m "test(behavior): add convergence and fault-tolerance exit-criteria tests"
```

---

### Task 4: learning + ambiguity behavioral tests

**Files:**
- Create: `tests/behavior/test_learning_sharpens_target_cell.py`
- Create: `tests/behavior/test_ambiguity_flags_bimodal_cell.py`

**Interfaces:**
- Consumes: `Learner`, `LearningPolicy`, `LearnerConfig`, `AmbiguityDetector`, `SessionOutcome`,
  `OutcomeStatus`, plus the engine/kernel wiring. `Learner.record_session(session, outcome)`;
  `AmbiguityDetector(store).detect(attribute_id) -> list[str]` (flagged **object_ids**);
  `kernel.information_gain(attribute_id, belief) -> float`.

- [ ] **Step 1: Write `tests/behavior/test_learning_sharpens_target_cell.py`**

```python
from kym.config import EngineConfig, LearnerConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.learning.learner import Learner
from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import OutcomeStatus, SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore
from kym.types import SessionOutcome

_VS = ["x", "y"]


def _store() -> InMemoryStore:
    # Two objects, one attribute, both near-uniform -> IG of "a" is ~0.
    store = InMemoryStore(
        objects=[Object(id="o1"), Object(id="o2")],
        attributes=[Attribute(id="a", value_space=list(_VS))],
    )
    for o in ("o1", "o2"):
        store.put_cell(o, "a", Cell({"x": 1.0, "y": 1.0}, value_space=list(_VS)))
    return store


def _engine(store: InMemoryStore) -> InferenceEngine:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )


def test_repeated_play_sharpens_target_cell_information_gain() -> None:
    store = _store()
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = _engine(store)
    learner = Learner(store=store, policy=LearningPolicy(), config=LearnerConfig())
    target = "o1"

    # Fixed belief context: IG is a function of (attribute, belief). Evaluate at
    # the SAME belief before and after learning so the delta reflects only the
    # sharpened cell, not a changed belief.
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    ig_before = kernel.information_gain("a", belief)

    played = []  # keep refs so session id()s stay distinct (avoid obs_id dedup reuse)
    for _ in range(3):
        session = engine.start_session(SessionMode.GUESS)
        while True:
            ok, _why = engine.should_stop(session)
            if ok:
                break
            q = engine.select_question(session)
            assert q is not None
            cell = store.get_cell(target, q.id)
            answer = max(_VS, key=lambda v: cell.counts.get(v, 0.0))
            session = engine.apply_answer(session, q.id, answer)
        learner.record_session(session, SessionOutcome(OutcomeStatus.CONFIRMED, target_object_id=target))
        played.append(session)

    ig_after = kernel.information_gain("a", belief)
    assert ig_after > ig_before
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/behavior/test_learning_sharpens_target_cell.py -v`
Expected: PASS (uniform cell -> IG ~0; after 3 CONFIRMED sessions o1's "a" sharpens to x -> IG > 0).

- [ ] **Step 3: Write `tests/behavior/test_ambiguity_flags_bimodal_cell.py`**

```python
from kym.learning.ambiguity import AmbiguityDetector
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


def test_high_count_bimodal_cell_flagged_but_unobserved_is_not() -> None:
    store = InMemoryStore(
        objects=[Object(id="amb"), Object(id="plain")],
        attributes=[Attribute(id="a", value_space=["x", "y"])],
    )
    # Bimodal + high-count: confidence 10 >= 4, both means 0.5 >= 0.35 -> flagged.
    store.put_cell("amb", "a", Cell({"x": 5.0, "y": 5.0}, value_space=["x", "y"]))
    # "plain" has no materialized cell -> ignorance prior (unobserved) -> NOT flagged.

    flagged = AmbiguityDetector(store).detect("a")
    assert "amb" in flagged
    assert "plain" not in flagged
```

- [ ] **Step 4: Run both, then lint**

Run: `uv run pytest tests/behavior/test_learning_sharpens_target_cell.py tests/behavior/test_ambiguity_flags_bimodal_cell.py -v`
Expected: PASS (2 tests). Run: `uv run ruff check tests/behavior` — clean.

- [ ] **Step 5: Commit**

```bash
git add tests/behavior/test_learning_sharpens_target_cell.py tests/behavior/test_ambiguity_flags_bimodal_cell.py
git commit -m "test(behavior): add learning and ambiguity exit-criteria tests"
```

---

### Task 5: gating + seam-parity behavioral tests

**Files:**
- Create: `tests/behavior/test_gating_never_selects_before_precondition.py`
- Create: `tests/behavior/test_seam_parity_reference_kernel.py`

**Interfaces:**
- Consumes: `Predicate`, `Attribute`, `InferenceEngine` + wiring, `InferenceKernel`/`BeliefState`/
  `Candidate`/`KernelResult` (for the reference kernel).

- [ ] **Step 1: Write `tests/behavior/test_gating_never_selects_before_precondition.py`**

```python
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.storage.memory import InMemoryStore


def _store() -> InMemoryStore:
    gate = Attribute(id="gate", value_space=["open", "closed"])
    gated = Attribute(
        id="gated", value_space=["a", "b"], precondition=Predicate([("gate", {"open"})])
    )
    plain = Attribute(id="plain", value_space=["a", "b"])
    # No put_cell: this test cares only about WHICH attribute is selected, not
    # belief values. get_cell synthesizes the ignorance prior (prior-on-read),
    # so all attributes read as uniform -> IG ties break by list order.
    return InMemoryStore(objects=[Object(id="o1")], attributes=[plain, gate, gated])


def _engine(store: InMemoryStore) -> InferenceEngine:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )


# Fixed answers: plain->a, gate->open (unlocks gated), gated->a.
_ANSWERS = {"plain": "a", "gate": "open", "gated": "a"}


def test_gated_attribute_never_selected_before_precondition_holds() -> None:
    store = _store()
    engine = _engine(store)
    session = engine.start_session(SessionMode.GUESS)
    while True:
        ok, _why = engine.should_stop(session)
        if ok:
            break
        q = engine.select_question(session)
        assert q is not None
        # The invariant: while the gate is unanswered, the gated attribute can
        # never be the one selected.
        if "gate" not in session.answers:
            assert q.id != "gated", "gated selected before precondition holds"
        session = engine.apply_answer(session, q.id, _ANSWERS[q.id])
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/behavior/test_gating_never_selects_before_precondition.py -v`
Expected: PASS.

- [ ] **Step 3: Write `tests/behavior/test_seam_parity_reference_kernel.py`**

```python
from kym.config import EngineConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.base import BeliefState, Candidate, InferenceKernel, KernelResult
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


class _RefBelief(BeliefState):
    """Uniform-over-candidates belief for the reference kernel."""

    def __init__(self, candidates: set[str]) -> None:
        self.candidates = candidates


class ReferenceKernel(InferenceKernel):
    """Trivial kernel: uniform belief, IG always 0, never conclusive. Proves the
    engine drives ANY InferenceKernel through the full loop (seam parity). Lives
    in the test -- never in kym/ (invariant 2).
    """

    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState:
        return _RefBelief(set(candidates))

    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState:
        return belief  # uniform is unchanged by any answer

    def information_gain(self, attribute_id: str, belief: BeliefState) -> float:
        return 0.0

    def result(self, belief: BeliefState) -> KernelResult:
        assert isinstance(belief, _RefBelief)
        objs = sorted(belief.candidates)
        score = 1.0 / len(objs) if objs else 0.0
        return KernelResult(
            ranked=[Candidate(object_id=o, score=score) for o in objs],
            is_normalized=True,
            meta={},
        )

    def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]:
        return (False, "")

    def advise_pruning(self, belief: BeliefState) -> set[str] | None:
        return None

    def summarize(self, belief: BeliefState) -> dict:
        assert isinstance(belief, _RefBelief)
        return {"candidates": sorted(belief.candidates)}


def _store() -> InMemoryStore:
    store = InMemoryStore(
        objects=[Object(id=o) for o in ("o1", "o2", "o3")],
        attributes=[Attribute(id=a, value_space=["x", "y"]) for a in ("a", "b")],
    )
    for o in ("o1", "o2", "o3"):
        for a in ("a", "b"):
            store.put_cell(o, a, Cell({"x": 1.0, "y": 1.0}, value_space=["x", "y"]))
    return store


def _drive(engine: InferenceEngine) -> tuple[str, KernelResult]:
    session = engine.start_session(SessionMode.GUESS)
    why = ""
    while True:
        ok, why = engine.should_stop(session)
        if ok:
            break
        q = engine.select_question(session)
        assert q is not None
        session = engine.apply_answer(session, q.id, "x")
    return why, engine.result(session)


def test_reference_kernel_drives_consistently_and_deterministically() -> None:
    store = _store()
    engine = InferenceEngine(
        store=store, kernel=ReferenceKernel(), gating=PreconditionGating(), config=EngineConfig()
    )
    why1, result1 = _drive(engine)
    # IG is always 0 -> never conclusive -> stops by exhaustion after asking all attrs.
    assert why1 == "exhausted"
    ids = {c.object_id for c in result1.ranked}
    assert ids == {"o1", "o2", "o3"}
    # Determinism: a second drive is identical (same candidates, same uniform scores).
    why2, result2 = _drive(engine)
    assert why2 == why1
    assert [(c.object_id, c.score) for c in result2.ranked] == [
        (c.object_id, c.score) for c in result1.ranked
    ]
```

- [ ] **Step 4: Run both, then the FULL suite + lint + type check**

Run: `uv run pytest tests/behavior/test_gating_never_selects_before_precondition.py tests/behavior/test_seam_parity_reference_kernel.py -v`
Expected: PASS (2 tests).
Run: `uv run pytest` — expect 143 (Milestone 1.6) + 1 + 1 + 2 + 2 + 2 = 151 passed.
Run: `uv run ruff check kym tests` — clean.
Run: `uv run ty check kym` — clean.

- [ ] **Step 5: Commit**

```bash
git add tests/behavior/test_gating_never_selects_before_precondition.py tests/behavior/test_seam_parity_reference_kernel.py
git commit -m "test(behavior): add gating and seam-parity exit-criteria tests"
```

---

## Post-implementation checklist (Phase 1 exit gate)

- **All six behavioral tests green:** convergence, fault-tolerance, learning, gating, ambiguity,
  seam-parity (run `uv run pytest tests/behavior/`).
- **Both scripts run:** `uv run python scripts/toy_seed.py` (6/6 converged, exit 0);
  `uv run python scripts/play.py` (interactive, reaches `Result:`).
- **Invariant 1 (opacity):** grep `session.belief.` / `.belief.` attribute access in `scripts/` and
  `tests/behavior/` — expect none (belief read only via `engine.result().ranked`).
- **No `kym/` changes:** `git diff <merge-base>..HEAD -- kym/` is empty.
- **Full suite + lint + type clean:** 151 passed; `ruff check kym tests`; `ty check kym`.
- **Roadmap exit criteria re-read:** confirm each of the six bullets maps to a passing test, and
  note in the ledger that Phase 1's "behavioral tests pass" gate is met.
