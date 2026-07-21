# kym Milestone 1.4 (Engine) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rewrite `Predicate` to match the doc, add `GatingPolicy`/`PreconditionGating`, and build `InferenceEngine`/`Session` — the kernel-agnostic orchestrator driving the ask→answer→update→stop loop.

**Architecture:** Four sequential tasks. Task 1 rewrites `kym/model/predicate.py` from an ABC-with-subclasses to a frozen declarative dataclass (`clauses` + `evaluate`), reopening Milestone 1.0 code. Task 2 adds `kym/engine/gating.py`. Task 3 adds `SessionMode` to `enums.py`, `EngineConfig` to `config.py`, and the `Session` dataclass. Task 4 builds `InferenceEngine` and wires everything into the session loop.

**Tech Stack:** Python ≥3.12, uv, ruff (`select=ALL`), ty, pytest.

## Global Constraints

- **Toolchain:** uv + ruff + ty + pytest. ruff `select = ["ALL"]`, `ignore = ["D", "COM812", "ISC001", "TC", "A003"]`, `line-length = 100`, `target-version = "py312"`. `per-file-ignores` for `tests/**/*.py`: `S101`, `PLR2004`, `INP001`. ty strict (`possibly-unresolved-reference = "error"`).
- **Layout:** flat `kym/`-at-root. `tests/` mirrors, no `__init__.py` under `tests/`. Test module basenames must be unique across the whole `tests/` tree (pytest collects rootdir-relative without `__init__.py`) — so name engine tests `tests/engine/test_gating.py` and `tests/engine/test_inference.py` (not `test_base.py`, which collides with `tests/storage/test_base.py` and `tests/kernel/test_kernel_base.py`).
- **`Predicate` is a frozen dataclass** with `clauses: list[tuple[str, set[str]]]` and `evaluate(self, answers: Mapping[str, str]) -> bool`. No ABC, no `AnswerEquals`. Empty `clauses` ⇒ `evaluate` returns `True` (no precondition = always eligible).
- **`GatingPolicy(ABC)`** with `is_eligible(self, attribute: Attribute, answers: Mapping[str, str]) -> bool`; **`PreconditionGating`** (default): `attribute.precondition is None or attribute.precondition.evaluate(answers)`.
- **`EngineConfig`** (frozen dataclass, `kym/config.py`): `max_questions: int | None = None`, `learn_injection_rate: float = 0.0`.
- **`SessionMode(Enum)`** (`kym/model/enums.py`): `GUESS`, `RECOMMEND`, `LEARN`. All three treated identically by the engine in 1.4.
- **`InferenceEngine.__init__(self, store, kernel: InferenceKernel, gating: GatingPolicy, config: EngineConfig)`** — holds all four; never imports `NaiveBayesKernel` (kernel is injected).
- **Priors sourcing (in `start_session`):** for each candidate `o`, weight = `store.get_priors().get(o).weight` if present else `store.get_object(o).prior_weight`. The engine resolves the two prior sources.
- **`candidate_filter: set[str] | None`:** when non-None, restricts candidates to that subset; raises `ValueError` if it names an unknown `object_id`.
- **`select_question` ties:** first in iteration order (stable `max()` over `eligible_attributes`'s order). Returns `None` ONLY when no eligible attributes.
- **`should_stop` composes three:** `kernel.is_conclusive(belief)` → kernel's reason; else `not eligible_attributes(s)` → `"exhausted"`; else `max_questions is not None and len(s.asked) >= max_questions` → `"max_questions"`; else `(False, "")`.
- **`apply_answer` returns a NEW `Session`; never mutates `s` or `s.belief`.** Fresh `answers`/`asked` collections, new belief from `kernel.update`, updated `live` from `kernel.advise_pruning(belief)` (fall back to existing `live` if kernel returns `None`).
- **BeliefState opacity (invariant #1):** the engine NEVER reads inside `s.belief`. It only passes it to kernel methods and stores the return value. This is the first milestone to exercise this invariant in real code.
- **No I/O / network / `print`** anywhere in `kym/`. No domain vocabulary. `kym/engine/__init__.py` is docstring-only, no re-exports (project convention from Milestones 1.0–1.3).
- **Commits:** every commit message ends with a `Co-Authored-By: Claude <noreply@anthropic.com>` trailer.

---

## File Structure

| File | Responsibility |
|---|---|
| `kym/model/predicate.py` | **Rewritten** (Task 1): `Predicate` frozen dataclass (clauses + evaluate) |
| `tests/model/test_predicate.py` | **Rewritten** (Task 1): clause-based tests |
| `tests/model/test_attribute.py` | **Modified** (Task 1): `AnswerEquals(...)` → `Predicate([...])` |
| `kym/engine/__init__.py` | **New** (Task 2): subpackage marker, docstring-only |
| `kym/engine/gating.py` | **New** (Task 2): `GatingPolicy`, `PreconditionGating` |
| `tests/engine/test_gating.py` | **New** (Task 2): gating behavior |
| `kym/model/enums.py` | **Modified** (Task 3): add `SessionMode` |
| `kym/config.py` | **Modified** (Task 3): add `EngineConfig` |
| `kym/engine/session.py` | **New** (Task 3): `Session` dataclass |
| `kym/engine/inference.py` | **New** (Task 4): `InferenceEngine` |
| `tests/engine/test_inference.py` | **New** (Task 4): engine integration |

---

## Task 1: Rewrite `Predicate` to match the doc (reopens Milestone 1.0)

**Files:**
- Modify: `kym/model/predicate.py`, `tests/model/test_predicate.py`, `tests/model/test_attribute.py`

**Interfaces:**
- Consumes: `collections.abc.Mapping` (stdlib).
- Produces: `Predicate` frozen dataclass with `clauses: list[tuple[str, set[str]]]` and `evaluate(self, answers: Mapping[str, str]) -> bool`. Used by Task 2's `PreconditionGating` and by `Attribute.precondition` (unchanged type `Predicate | None`).

- [ ] **Step 1: Rewrite `tests/model/test_predicate.py`**

```python
from kym.model.predicate import Predicate


def test_predicate_single_clause_match() -> None:
    pred = Predicate([("color", {"red"})])
    assert pred.evaluate({"color": "red"}) is True


def test_predicate_single_clause_mismatch() -> None:
    pred = Predicate([("color", {"red"})])
    assert pred.evaluate({"color": "blue"}) is False


def test_predicate_clause_unanswered_is_false() -> None:
    pred = Predicate([("color", {"red"})])
    assert pred.evaluate({}) is False


def test_predicate_empty_clauses_always_eligible() -> None:
    pred = Predicate([])
    assert pred.evaluate({}) is True
    assert pred.evaluate({"color": "blue"}) is True


def test_predicate_multi_clause_is_and() -> None:
    pred = Predicate([("category", {"food"}), ("temperature", {"hot", "warm"})])
    assert pred.evaluate({"category": "food", "temperature": "hot"}) is True
    assert pred.evaluate({"category": "food", "temperature": "cold"}) is False
    assert pred.evaluate({"category": "drink", "temperature": "hot"}) is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/model/test_predicate.py -v`
Expected: FAIL — `ImportError: cannot import name 'Predicate'` (the old file exports `Predicate` as an ABC and `AnswerEquals`, but the test now constructs `Predicate([(...)])` which the ABC can't do; or `AnswerEquals` import still present). Either way RED.

- [ ] **Step 3: Rewrite `kym/model/predicate.py`**

```python
from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Predicate:
    """A declarative gating condition over the answer history.

    An AND of clauses, each `(attribute_id, allowed_values)`: holds iff every
    clause's attribute was answered with a value in its allowed set. Empty
    clauses means no precondition (always eligible). Declarative on purpose
    (data, not a lambda) so it round-trips through storage. See
    architecture.md section 2.
    """

    clauses: list[tuple[str, set[str]]] = field(default_factory=list)

    def evaluate(self, answers: Mapping[str, str]) -> bool:
        return all(
            answers.get(attribute_id) in allowed_values
            for attribute_id, allowed_values in self.clauses
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/model/test_predicate.py -v`
Expected: PASS (`5 passed`).

- [ ] **Step 5: Fix `tests/model/test_attribute.py` (it imports the removed `AnswerEquals`)**

Change the import line `from kym.model.predicate import AnswerEquals` → `from kym.model.predicate import Predicate`, and the precondition construction `AnswerEquals("category", "food")` → `Predicate([("category", {"food"})])`. The full updated file:

```python
from kym.model.attribute import Attribute
from kym.model.enums import AttributeKind
from kym.model.predicate import Predicate


def test_attribute_defaults() -> None:
    a = Attribute(id="color", value_space=["red", "blue", "not_applicable"])
    assert a.id == "color"
    assert a.value_space == ["red", "blue", "not_applicable"]
    assert a.kind is AttributeKind.OBJECTIVE
    assert a.precondition is None
    assert a.gamma == 1.0


def test_attribute_carries_precondition() -> None:
    pre = Predicate([("category", {"food"})])
    a = Attribute(
        id="flavor",
        value_space=["sweet", "not_applicable"],
        precondition=pre,
    )
    assert a.precondition is pre
```

- [ ] **Step 6: Run the model test suite to confirm nothing else broke**

Run: `uv run pytest tests/model/ -v`
Expected: PASS (all model tests, including the rewritten `test_predicate.py` and fixed `test_attribute.py`).

- [ ] **Step 7: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors. Note: `Predicate` is now a frozen dataclass with a mutable-default `clauses: list[...] = field(default_factory=list)` — that's fine (frozen dataclasses allow mutable defaults via `field(default_factory=...)`); the field-default-mutable antipattern only applies to bare `= []`. If ruff or ty complains about `list[tuple[str, set[str]]]` typing, the syntax is valid on 3.12.

- [ ] **Step 8: Commit**

```bash
git add kym/model/predicate.py tests/model/test_predicate.py tests/model/test_attribute.py
git commit -m "refactor(model): rewrite Predicate as declarative clauses dataclass (match architecture.md)"
```

(remember the `Co-Authored-By: Claude <noreply@anthropic.com>` trailer)

---

## Task 2: `GatingPolicy` + `PreconditionGating`

**Files:**
- Create: `kym/engine/__init__.py`, `kym/engine/gating.py`, `tests/engine/test_gating.py`

**Interfaces:**
- Consumes: `Attribute` (`kym.model.attribute`), `Predicate` (`kym.model.predicate`, Task 1), `collections.abc.Mapping`.
- Produces: `GatingPolicy(ABC)` with abstract `is_eligible(self, attribute: Attribute, answers: Mapping[str, str]) -> bool`; `PreconditionGating(GatingPolicy)` concrete. Used by Task 4's `InferenceEngine.eligible_attributes`.

- [ ] **Step 1: Create `kym/engine/__init__.py`**

```python
"""Kernel-agnostic orchestration: the ask-answer-update-stop loop over a store and kernel."""
```

- [ ] **Step 2: Write the failing tests (`tests/engine/test_gating.py`)**

```python
from kym.engine.gating import PreconditionGating
from kym.model.attribute import Attribute
from kym.model.predicate import Predicate


def test_none_precondition_is_always_eligible() -> None:
    gating = PreconditionGating()
    attr = Attribute(id="color", value_space=["red", "blue"])
    assert gating.is_eligible(attr, {}) is True
    assert gating.is_eligible(attr, {"color": "red"}) is True


def test_predicate_precondition_satisfied_is_eligible() -> None:
    gating = PreconditionGating()
    attr = Attribute(
        id="spice",
        value_space=["mild", "hot"],
        precondition=Predicate([("category", {"food"})]),
    )
    assert gating.is_eligible(attr, {"category": "food"}) is True


def test_predicate_precondition_unsatisfied_is_ineligible() -> None:
    gating = PreconditionGating()
    attr = Attribute(
        id="spice",
        value_space=["mild", "hot"],
        precondition=Predicate([("category", {"food"})]),
    )
    assert gating.is_eligible(attr, {"category": "drink"}) is False
    assert gating.is_eligible(attr, {}) is False
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/engine/test_gating.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.engine.gating'`.

- [ ] **Step 4: Implement `kym/engine/gating.py`**

```python
from abc import ABC, abstractmethod
from collections.abc import Mapping

from kym.model.attribute import Attribute


class GatingPolicy(ABC):
    """Decides whether an attribute may be asked given the answer history.

    Gating uses only `answers` (answer history) -- kernel-agnostic -- so it
    stays clean in the core. See architecture.md section 5.
    """

    @abstractmethod
    def is_eligible(self, attribute: Attribute, answers: Mapping[str, str]) -> bool: ...


class PreconditionGating(GatingPolicy):
    """The default gating: an attribute is eligible if it has no precondition,
    or its precondition's clauses are satisfied by the answers so far.
    """

    def is_eligible(self, attribute: Attribute, answers: Mapping[str, str]) -> bool:
        if attribute.precondition is None:
            return True
        return attribute.precondition.evaluate(answers)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/engine/test_gating.py -v`
Expected: PASS (`3 passed`).

- [ ] **Step 6: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 7: Commit**

```bash
git add kym/engine/__init__.py kym/engine/gating.py tests/engine/test_gating.py
git commit -m "feat(engine): add GatingPolicy and PreconditionGating"
```

---

## Task 3: `SessionMode`, `EngineConfig`, `Session`

**Files:**
- Modify: `kym/model/enums.py`, `kym/config.py`
- Create: `kym/engine/session.py`
- Test: `tests/engine/test_session.py` (new — covers `Session` construction; `SessionMode`/`EngineConfig` are simple enough to cover via their use in Task 4's tests, but `Session` warrants a small smoke test for field defaults)

**Interfaces:**
- Consumes: `BeliefState` (`kym.kernel.base`).
- Produces: `SessionMode(Enum)` in `kym.model.enums`; `EngineConfig` frozen dataclass in `kym.config`; `Session` dataclass in `kym.engine.session` with fields `mode: SessionMode`, `belief: BeliefState`, `answers: dict[str, str]`, `asked: set[str]`, `live: set[str]`. Used by Task 4's `InferenceEngine`.

- [ ] **Step 1: Add `SessionMode` to `kym/model/enums.py`**

Append a new enum class after `CellState`:

```python
class SessionMode(Enum):
    """What kind of session the engine is running.

    GUESS: identify the single best object. RECOMMEND: surface a ranked set.
    LEARN: use learning-optimized question selection. All three are treated
    identically by the engine in Milestone 1.4 (mode-specific behavior is a
    later concern). See architecture.md section 5.
    """

    GUESS = "guess"
    RECOMMEND = "recommend"
    LEARN = "learn"
```

- [ ] **Step 2: Add `EngineConfig` to `kym/config.py`**

Append after the existing `NaiveBayesConfig`:

```python
@dataclass(frozen=True)
class EngineConfig:
    """Engine-owned config (NOT the kernel's config). See architecture.md section 11."""

    max_questions: int | None = None
    learn_injection_rate: float = 0.0
```

- [ ] **Step 3: Write the failing test (`tests/engine/test_session.py`)**

```python
from kym.engine.session import Session
from kym.kernel.base import BeliefState
from kym.model.enums import SessionMode


class _MarkerBelief(BeliefState):
    pass


def test_session_defaults() -> None:
    session = Session(mode=SessionMode.GUESS, belief=_MarkerBelief())
    assert session.mode is SessionMode.GUESS
    assert session.answers == {}
    assert session.asked == set()
    assert session.live == set()
```

- [ ] **Step 4: Run test to verify it fails**

Run: `uv run pytest tests/engine/test_session.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.engine.session'`.

- [ ] **Step 5: Implement `kym/engine/session.py`**

```python
from dataclasses import dataclass, field

from kym.kernel.base import BeliefState
from kym.model.enums import SessionMode


@dataclass
class Session:
    """The mutable-by-construction, immutable-by-convention state of one engine session.

    The engine treats a Session as logically immutable: `apply_answer` returns
    a fresh Session rather than mutating this one (determinism, no hidden
    state -- CLAUDE.md). `belief` is OPAQUE: the engine never reads inside it;
    it only passes it back to the kernel. See architecture.md section 5.
    """

    mode: SessionMode
    belief: BeliefState
    answers: dict[str, str] = field(default_factory=dict)
    asked: set[str] = field(default_factory=set)
    live: set[str] = field(default_factory=set)
```

- [ ] **Step 6: Run test to verify it passes**

Run: `uv run pytest tests/engine/test_session.py -v`
Expected: PASS (`1 passed`).

- [ ] **Step 7: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 8: Commit**

```bash
git add kym/model/enums.py kym/config.py kym/engine/session.py tests/engine/test_session.py
git commit -m "feat(engine): add SessionMode, EngineConfig, Session"
```

---

## Task 4: `InferenceEngine`

**Files:**
- Create: `kym/engine/inference.py`, `tests/engine/test_inference.py`

**Interfaces:**
- Consumes: `KnowledgeStore` (`kym.storage.base`), `InferenceKernel` (`kym.kernel.base`), `GatingPolicy` (Task 2), `EngineConfig` (Task 3), `Session`/`SessionMode` (Task 3), `Attribute`/`Object`/`Prior` (`kym.model`).
- Produces: `InferenceEngine` — the last piece of this plan. Nothing downstream in this plan consumes it.

- [ ] **Step 1: Write the failing tests (`tests/engine/test_inference.py`)**

This file is large (the engine's behavior is broad); write it in full now and run it as one RED, then implement to one GREEN.

```python
import pytest

from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.model.prior import Prior
from kym.storage.memory import InMemoryStore


def _engine(store: InMemoryStore, config: EngineConfig | None = None) -> InferenceEngine:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=config or EngineConfig()
    )


def _store() -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [
        Attribute(id="splits", value_space=["yes", "no"]),
        Attribute(id="uniform", value_space=["yes", "no"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    store.put_cell("o1", "splits", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"]))
    store.put_cell("o2", "splits", Cell({"yes": 1.0, "no": 9.0}, value_space=["yes", "no"]))
    store.put_cell("o1", "uniform", Cell({"yes": 5.0, "no": 5.0}, value_space=["yes", "no"]))
    store.put_cell("o2", "uniform", Cell({"yes": 5.0, "no": 5.0}, value_space=["yes", "no"]))
    return store


def test_start_session_builds_candidate_set_from_all_objects() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    assert session.live == {"o1", "o2"}
    assert session.mode is SessionMode.GUESS


def test_start_session_candidate_filter_restricts_candidates() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS, candidate_filter={"o1"})
    assert session.live == {"o1"}


def test_start_session_candidate_filter_rejects_unknown_id() -> None:
    engine = _engine(_store())
    with pytest.raises(ValueError):
        engine.start_session(SessionMode.GUESS, candidate_filter={"nope"})


def test_start_session_prior_override_takes_precedence() -> None:
    store = _store()
    # Override o1's prior weight via a Prior in the store.
    store_with_priors = InMemoryStore(
        objects=[Object(id="o1"), Object(id="o2")],
        attributes=[Attribute(id="splits", value_space=["yes", "no"])],
        priors={"o1": Prior(object_id="o1", weight=9.0)},
    )
    store_with_priors.put_cell("o1", "splits", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"]))
    store_with_priors.put_cell("o2", "splits", Cell({"yes": 1.0, "no": 9.0}, value_space=["yes", "no"]))
    engine = _engine(store_with_priors)
    session = engine.start_session(SessionMode.GUESS)
    result = engine.result(session)
    scores = {c.object_id: c.score for c in result.ranked}
    assert scores["o1"] == pytest.approx(0.9)
    assert scores["o2"] == pytest.approx(0.1)


def test_start_session_falls_back_to_object_prior_weight() -> None:
    # No Prior overrides: both objects use Object.prior_weight=1.0 -> uniform.
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    scores = {c.object_id: c.score for c in engine.result(session).ranked}
    assert scores["o1"] == pytest.approx(0.5)
    assert scores["o2"] == pytest.approx(0.5)


def test_eligible_attributes_excludes_asked_and_respects_gating() -> None:
    # Two attributes: "plain" (no precondition) and "gated" (needs gate=open).
    # "gate" itself is an attribute the user answers to unlock "gated".
    gate = Attribute(id="gate", value_space=["open", "closed"])
    gated = Attribute(
        id="gated", value_space=["a", "b"], precondition=Predicate([("gate", {"open"})])
    )
    plain = Attribute(id="plain", value_space=["a", "b"])
    store = InMemoryStore(
        objects=[Object(id="o1")],
        attributes=[plain, gate, gated],
    )
    engine = _engine(store)
    session = engine.start_session(SessionMode.GUESS)

    # At start: "plain" and "gate" eligible; "gated" blocked (gate unanswered).
    assert {a.id for a in engine.eligible_attributes(session)} == {"plain", "gate"}

    # After answering "plain": it's now asked (excluded); "gate" still eligible,
    # "gated" still blocked.
    session2 = engine.apply_answer(session, "plain", "a")
    assert {a.id for a in engine.eligible_attributes(session2)} == {"gate"}


def test_gating_unblocks_after_precondition_answered() -> None:
    gate = Attribute(id="gate", value_space=["open", "closed"])
    gated = Attribute(
        id="gated", value_space=["a", "b"], precondition=Predicate([("gate", {"open"})])
    )
    store = InMemoryStore(objects=[Object(id="o1")], attributes=[gate, gated])
    engine = _engine(store)
    session = engine.start_session(SessionMode.GUESS)
    assert "gated" not in {a.id for a in engine.eligible_attributes(session)}
    session2 = engine.apply_answer(session, "gate", "open")
    assert "gated" in {a.id for a in engine.eligible_attributes(session2)}


def test_select_question_picks_max_information_gain_attribute() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    question = engine.select_question(session)
    assert question is not None
    assert question.id == "splits"  # "splits" discriminates; "uniform" has IG ~0


def test_select_question_none_when_no_eligible() -> None:
    store = _store()
    # Make both attributes already-asked by seeding an asked session indirectly:
    engine = _engine(store)
    session = engine.start_session(SessionMode.GUESS)
    session = engine.apply_answer(session, "splits", "yes")
    session = engine.apply_answer(session, "uniform", "yes")
    assert engine.select_question(session) is None


def test_apply_answer_returns_new_session_and_does_not_mutate_input() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    before_belief = session.belief
    before_answers = dict(session.answers)
    session2 = engine.apply_answer(session, "splits", "yes")
    assert session2 is not session
    assert session.belief is before_belief  # input belief unchanged
    assert session.answers == before_answers  # input answers unchanged
    assert session2.answers == {"splits": "yes"}
    assert session2.asked == {"splits"}


def test_should_stop_false_at_start() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    ok, why = engine.should_stop(session)
    assert ok is False
    assert why == ""


def test_should_stop_exhausted_when_all_attributes_asked() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    session = engine.apply_answer(session, "splits", "yes")
    session = engine.apply_answer(session, "uniform", "yes")
    ok, why = engine.should_stop(session)
    assert ok is True
    assert why == "exhausted"


def test_should_stop_max_questions() -> None:
    engine = _engine(_store(), EngineConfig(max_questions=1))
    session = engine.start_session(SessionMode.GUESS)
    session = engine.apply_answer(session, "splits", "yes")
    ok, why = engine.should_stop(session)
    assert ok is True
    assert why == "max_questions"


def test_full_session_loop_converges_to_correct_object() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    # Drive the loop: ask the best question, answer it, repeat until stop.
    max_iters = 10
    for _ in range(max_iters):
        ok, _why = engine.should_stop(session)
        if ok:
            break
        question = engine.select_question(session)
        if question is None:
            break
        # Answer with the value that favors o1 (the cell o1 has more "yes" mass on "splits").
        answer = "yes" if question.id == "splits" else "yes"
        session = engine.apply_answer(session, question.id, answer)
    result = engine.result(session)
    assert result.ranked[0].object_id == "o1"


def test_determinism_two_identical_sessions_match() -> None:
    engine = _engine(_store())
    s1 = engine.start_session(SessionMode.GUESS)
    s2 = engine.start_session(SessionMode.GUESS)
    s1 = engine.apply_answer(s1, "splits", "yes")
    s2 = engine.apply_answer(s2, "splits", "yes")
    r1 = {c.object_id: c.score for c in engine.result(s1).ranked}
    r2 = {c.object_id: c.score for c in engine.result(s2).ranked}
    assert r1 == r2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/engine/test_inference.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.engine.inference'`. (The test file as written in Step 1 is complete and correct — do NOT add or fix any imports; `Predicate` is already imported at module top.)

- [ ] **Step 3: Implement `kym/engine/inference.py`**

```python
from collections.abc import Iterable

from kym.config import EngineConfig
from kym.engine.gating import GatingPolicy
from kym.engine.session import Session
from kym.kernel.base import InferenceKernel, KernelResult
from kym.model.attribute import Attribute
from kym.model.enums import SessionMode
from kym.storage.base import KnowledgeStore


class InferenceEngine:
    """Kernel-agnostic orchestrator: drives the ask-answer-update-stop loop.

    Holds ONE injected kernel; swapping kernels = constructing with a
    different one. The engine contains zero inference math. It NEVER reads
    inside a BeliefState (invariant 1) -- it passes `session.belief` to
    kernel methods and stores the return value. See architecture.md section 5.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        kernel: InferenceKernel,
        gating: GatingPolicy,
        config: EngineConfig,
    ) -> None:
        self._store = store
        self._kernel = kernel
        self._gating = gating
        self._config = config

    def start_session(
        self,
        mode: SessionMode,
        candidate_filter: set[str] | None = None,
    ) -> Session:
        all_ids = {o.id for o in self._store.list_objects()}
        if candidate_filter is None:
            candidates = all_ids
        else:
            unknown = candidate_filter - all_ids
            if unknown:
                msg = f"candidate_filter references unknown object ids: {sorted(unknown)}"
                raise ValueError(msg)
            candidates = candidate_filter
        priors = self._priors_for(candidates)
        belief = self._kernel.init_belief(candidates, priors)
        return Session(mode=mode, belief=belief, live=set(candidates))

    def eligible_attributes(self, session: Session) -> list[Attribute]:
        return [
            attr
            for attr in self._store.list_attributes()
            if attr.id not in session.asked
            and self._gating.is_eligible(attr, session.answers)
        ]

    def select_question(self, session: Session) -> Attribute | None:
        eligible = self.eligible_attributes(session)
        if not eligible:
            return None
        # Stable argmax: first in iteration order on ties (Python's max keeps
        # the first max element for equal keys). information_gain is called
        # per attribute; the kernel owns the math.
        return max(
            eligible,
            key=lambda attr: self._kernel.information_gain(attr.id, session.belief),
        )

    def apply_answer(self, session: Session, attribute_id: str, answer: str) -> Session:
        new_answers = {**session.answers, attribute_id: answer}
        new_asked = session.asked | {attribute_id}
        new_belief = self._kernel.update(session.belief, attribute_id, answer)
        pruned = self._kernel.advise_pruning(new_belief)
        new_live = pruned if pruned is not None else session.live
        return Session(
            mode=session.mode,
            belief=new_belief,
            answers=new_answers,
            asked=new_asked,
            live=new_live,
        )

    def should_stop(self, session: Session) -> tuple[bool, str]:
        ok, why = self._kernel.is_conclusive(session.belief)
        if ok:
            return True, why
        if not self.eligible_attributes(session):
            return True, "exhausted"
        if self._config.max_questions is not None and len(session.asked) >= self._config.max_questions:
            return True, "max_questions"
        return False, ""

    def result(self, session: Session) -> KernelResult:
        return self._kernel.result(session.belief)

    def _priors_for(self, candidates: Iterable[str]) -> dict[str, float]:
        stored_priors = self._store.get_priors()
        priors: dict[str, float] = {}
        for object_id in candidates:
            prior = stored_priors.get(object_id)
            if prior is not None:
                priors[object_id] = prior.weight
            else:
                priors[object_id] = self._store.get_object(object_id).prior_weight
        return priors
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/engine/test_inference.py -v`
Expected: PASS (all tests, ~14). If `test_full_session_loop_converges_to_correct_object` fails because the loop doesn't converge within 10 iters, debug the actual engine behavior; do NOT raise `max_iters` or weaken the assertion to make it pass.

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Run the full project suite**

Run: `uv run pytest`
Expected: all tests pass, `0 failed`. Baseline 80 (Milestones 1.0–1.3) + Part 0 net (`test_predicate.py` 3→5, +2) + Task 2 (`test_gating.py` 3) + Task 3 (`test_session.py` 1) + Task 4 (`test_inference.py` ~14) = ~100. Confirm the actual count and that nothing is skipped/errored.

- [ ] **Step 7: Commit**

```bash
git add kym/engine/inference.py tests/engine/test_inference.py
git commit -m "feat(engine): add InferenceEngine (kernel-agnostic ask-answer-update-stop loop)"
```

---

## Done criteria for this plan

- `uv run pytest` green — full suite, `0 failed`.
- `uv run ruff check kym tests` clean.
- `uv run ty check kym` clean.
- `Predicate` is the declarative `clauses`/`evaluate` dataclass (no ABC, no `AnswerEquals`).
- `GatingPolicy`/`PreconditionGating` gate on answer history only (kernel-agnostic).
- `InferenceEngine` implements the full session loop: `start_session` (with candidate_filter validation + priors sourcing), `eligible_attributes`, `select_question` (stable argmax), `apply_answer` (new Session, no mutation), `should_stop` (three-way: conclusive/exhausted/max_questions), `result`.
- **Invariant #1 holds:** the engine never reads inside a `BeliefState` — verify by inspection of `kym/engine/inference.py` (it only passes `session.belief` to kernel methods).
- No domain vocabulary, no I/O, no import of `NaiveBayesKernel` anywhere in `kym/engine/`.
