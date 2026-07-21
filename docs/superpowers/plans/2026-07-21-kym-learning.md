# kym Milestone 1.5 (Learning) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `kym/learning/` — `LearningPolicy`, `Learner` (additive counts, γ forgetting, dedup, provenance, source retraction with decay correction), `AmbiguityDetector` — plus the supporting `OutcomeStatus` enum and `kym/types.py`'s `SessionOutcome`.

**Architecture:** Five sequential tasks. Task 1 adds `OutcomeStatus` + `SessionOutcome` (the caller-resolves-target-object contract that keeps `Learner` kernel-free per invariant #1). Task 2 adds `LearningPolicy`. Task 3 adds `Learner.update_cell` (the core write path: dedup → policy gate → materialize → γ-forget → add → provenance). Task 4 adds `Learner.record_session`/`retract_source`/`seed` (the three callers of `update_cell`, including the decay-corrected retraction math). Task 5 adds `AmbiguityDetector`.

**Tech Stack:** Python ≥3.12, uv, ruff (`select=ALL`), ty, pytest.

## Global Constraints

- **Toolchain:** uv + ruff + ty + pytest. ruff `select = ["ALL"]`, `ignore = ["D", "COM812", "ISC001", "TC", "A003"]`, `line-length = 100`, `target-version = "py312"`. `per-file-ignores` for `tests/**/*.py`: `S101`, `PLR2004`, `INP001`. ty strict (`possibly-unresolved-reference = "error"`).
- **Layout:** flat `kym/`-at-root. `tests/` mirrors, no `__init__.py` under `tests/`. Test basenames unique across the whole `tests/` tree.
- **`SessionOutcome`** (`kym/types.py`, new file): frozen dataclass, `status: OutcomeStatus`, `target_object_id: str | None = None`. `__post_init__` raises `ValueError` if `target_object_id is None` and `status` is `CONFIRMED`, `CORRECTED`, or `ACCEPTED`. `ABANDONED` never requires it.
- **`OutcomeStatus`** (`kym/model/enums.py`, modified — append only): `CONFIRMED`, `CORRECTED`, `ACCEPTED`, `ABANDONED`.
- **`LearningPolicy`** (`kym/learning/policy.py`): fields `locked_sources: set[str] = field(default_factory=set)`, `gameplay_writable_kinds: set[AttributeKind] | None = None`. Method `may_write(self, cell: Cell, attribute: Attribute, source: str) -> bool`: `False` iff (a) any of `cell.provenance` has `.source in self.locked_sources` AND `source not in self.locked_sources`; OR (b) `self.gameplay_writable_kinds is not None` AND `source not in self.locked_sources` AND `attribute.kind not in self.gameplay_writable_kinds`. `True` otherwise.
- **`Learner.__init__(self, store: KnowledgeStore, policy: LearningPolicy, config: LearnerConfig)`** — no kernel (keeps invariant #1 intact; `record_session` reads only `session.answers`, a plain dict, plus the caller-supplied `outcome.target_object_id`).
- **`LearnerConfig`** (`kym/config.py`, new addition): frozen dataclass, no fields yet (`pass` body) — reserved for future learner knobs, per the doc's existing note.
- **`update_cell(self, object_id, attribute_id, value, weight, source, obs_id=None)` pipeline, in order:**
  1. Dedup: if `obs_id is not None` and any existing `cell.provenance` entry has `.obs_id == obs_id`, return without writing.
  2. Policy gate: if `not self.policy.may_write(cell, attribute, source)`, return without writing.
  3. γ-forget: `counts = {v: c * attribute.gamma for v, c in cell.counts.items()}`.
  4. Add: `counts[value] = counts.get(value, 0.0) + weight`.
  5. Append `Provenance(source=source, value=value, weight=weight, obs_id=obs_id)` to the cell's provenance list.
  6. `store.put_cell(object_id, attribute_id, cell_with_new_counts_and_provenance)`.
- **`record_session(self, session: Session, outcome: SessionOutcome) -> None`:** `ABANDONED` → no calls. Otherwise, for each `(attribute_id, answer)` in `session.answers.items()`: `self.update_cell(outcome.target_object_id, attribute_id, answer, weight=1.0, source="gameplay", obs_id=f"session:{id(session)}:{attribute_id}")`.
- **`retract_source(self, source: str) -> None`:** for every `(object_id, attribute_id)` in the cross product of `store.list_objects()` × `store.list_attributes()`: read the cell; if no provenance entry has `.source == source`, skip (no read-then-noop write beyond the initial read). Otherwise, let `N = len(cell.provenance)`; for each `(i, entry)` in `enumerate(cell.provenance)` where `entry.source == source`, subtract `entry.weight * attribute.gamma ** (N - 1 - i)` from `counts[entry.value]`; remove those entries from `provenance`; `put_cell` the corrected cell.
- **`seed(self, source: SeedSource, default_weight: float = 1.0) -> None`:** for each `record` in `source.iter_records()`: `self.update_cell(record.object_id, record.attribute_id, record.value, weight=(record.weight if record.weight is not None else default_weight), source=source.source_tag, obs_id=record.obs_id)`. `SeedSource`/`SeedRecord` are NOT built in this plan (no concrete source exists in Phase 1) — `seed`'s type hint references `kym.storage.seed.SeedSource`, which this plan does NOT create; **skip building `seed()`** in this plan since its dependency doesn't exist (see Task 4's note — `seed` is a documented future addition, not implemented now, to avoid an import of a module that doesn't exist).
- **`AmbiguityDetector`** (`kym/learning/ambiguity.py`): constructor `__init__(self, store: KnowledgeStore)`. `detect(self, attribute_id: str) -> list[str]`: return `object_id`s from `store.cells_for_attribute(attribute_id)` where `cell.confidence() >= MIN_CONFIDENCE_FOR_AMBIGUITY` and at least two distinct values in the attribute's `value_space` have `cell.mean(v) >= AMBIGUITY_MEAN_THRESHOLD`. Constants: `MIN_CONFIDENCE_FOR_AMBIGUITY = 4.0`, `AMBIGUITY_MEAN_THRESHOLD = 0.35` (tunable, `# ponytail:` style comment matching `Cell.state()`'s constants).
- **No I/O / network / `print`** anywhere in `kym/`. No domain vocabulary. `kym/learning/__init__.py` docstring-only, no re-exports (project convention).
- **Commits:** every commit message ends with a `Co-Authored-By: Claude <noreply@anthropic.com>` trailer.

---

## File Structure

| File | Responsibility |
|---|---|
| `kym/model/enums.py` | **Modified** (Task 1): add `OutcomeStatus` |
| `kym/types.py` | **New** (Task 1): `SessionOutcome` |
| `tests/model/test_enums.py` | **Modified** (Task 1): add `OutcomeStatus` membership test |
| `tests/test_types.py` | **New** (Task 1): `SessionOutcome` validation |
| `kym/learning/__init__.py` | **New** (Task 2): subpackage marker |
| `kym/learning/policy.py` | **New** (Task 2): `LearningPolicy` |
| `tests/learning/test_policy.py` | **New** (Task 2): `may_write` gate behavior |
| `kym/config.py` | **Modified** (Task 3): add `LearnerConfig` |
| `kym/learning/learner.py` | **New** (Task 3, extended Task 4): `Learner` |
| `tests/learning/test_learner.py` | **New** (Task 3, extended Task 4): `update_cell`, `record_session`, `retract_source` |
| `kym/learning/ambiguity.py` | **New** (Task 5): `AmbiguityDetector` |
| `tests/learning/test_ambiguity.py` | **New** (Task 5): `detect` behavior |

---

## Task 1: `OutcomeStatus` + `SessionOutcome`

**Files:**
- Modify: `kym/model/enums.py`, `tests/model/test_enums.py`
- Create: `kym/types.py`, `tests/test_types.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `OutcomeStatus(Enum)` with members `CONFIRMED`, `CORRECTED`, `ACCEPTED`, `ABANDONED`; `SessionOutcome` frozen dataclass (`status: OutcomeStatus`, `target_object_id: str | None = None`) with `__post_init__` validation. Used by Task 4's `Learner.record_session`.

- [ ] **Step 1: Append `OutcomeStatus` to `kym/model/enums.py`**

```python
class OutcomeStatus(Enum):
    """How a session ended, and what it means for learning.

    CONFIRMED: guess correct -> learn onto the confirmed object.
    CORRECTED: guess wrong -> learn onto the true object (target_object_id).
    ACCEPTED: recommend chosen -> light-weight learn onto the choice.
    ABANDONED: user quit -> no learning.
    See architecture.md section 11.
    """

    CONFIRMED = "confirmed"
    CORRECTED = "corrected"
    ACCEPTED = "accepted"
    ABANDONED = "abandoned"
```

- [ ] **Step 2: Write the failing test (append to `tests/model/test_enums.py`)**

```python
def test_outcome_status_members() -> None:
    assert {member.name for member in OutcomeStatus} == {
        "CONFIRMED",
        "CORRECTED",
        "ACCEPTED",
        "ABANDONED",
    }
```

Update the file's import line to `from kym.model.enums import AttributeKind, CellState, OutcomeStatus`.

- [ ] **Step 3: Run test to verify it fails, then passes**

Run: `uv run pytest tests/model/test_enums.py -v`
Expected: after Step 1's addition, PASS immediately (`3 passed`) — this is additive, not a strict RED/GREEN cycle, since `OutcomeStatus` was added in the same step as the test. Confirm no other test broke.

- [ ] **Step 4: Write the failing tests (`tests/test_types.py`)**

```python
import pytest

from kym.model.enums import OutcomeStatus
from kym.types import SessionOutcome


def test_confirmed_requires_target_object_id() -> None:
    with pytest.raises(ValueError, match="target_object_id"):
        SessionOutcome(status=OutcomeStatus.CONFIRMED)


def test_corrected_requires_target_object_id() -> None:
    with pytest.raises(ValueError, match="target_object_id"):
        SessionOutcome(status=OutcomeStatus.CORRECTED)


def test_accepted_requires_target_object_id() -> None:
    with pytest.raises(ValueError, match="target_object_id"):
        SessionOutcome(status=OutcomeStatus.ACCEPTED)


def test_abandoned_does_not_require_target_object_id() -> None:
    outcome = SessionOutcome(status=OutcomeStatus.ABANDONED)
    assert outcome.target_object_id is None


def test_confirmed_with_target_object_id_constructs() -> None:
    outcome = SessionOutcome(status=OutcomeStatus.CONFIRMED, target_object_id="o1")
    assert outcome.target_object_id == "o1"
```

- [ ] **Step 5: Run tests to verify they fail**

Run: `uv run pytest tests/test_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.types'`.

- [ ] **Step 6: Implement `kym/types.py`**

```python
from dataclasses import dataclass

from kym.model.enums import OutcomeStatus

_REQUIRES_TARGET = frozenset(
    {OutcomeStatus.CONFIRMED, OutcomeStatus.CORRECTED, OutcomeStatus.ACCEPTED}
)


@dataclass(frozen=True)
class SessionOutcome:
    """How a session ended, resolved by the caller (never by Learner).

    `target_object_id` is required for CONFIRMED/CORRECTED/ACCEPTED because
    resolving "the top-ranked object" requires reading a BeliefState, which
    only a kernel may interpret (invariant 1). The caller already holds the
    KernelResult from engine.result(session) and resolves the id there.
    See architecture.md section 11.
    """

    status: OutcomeStatus
    target_object_id: str | None = None

    def __post_init__(self) -> None:
        if self.status in _REQUIRES_TARGET and self.target_object_id is None:
            msg = f"target_object_id is required for status {self.status}"
            raise ValueError(msg)
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `uv run pytest tests/test_types.py -v`
Expected: PASS (`5 passed`).

- [ ] **Step 8: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 9: Commit**

```bash
git add kym/model/enums.py tests/model/test_enums.py kym/types.py tests/test_types.py
git commit -m "feat(model): add OutcomeStatus and SessionOutcome"
```

(remember the `Co-Authored-By: Claude <noreply@anthropic.com>` trailer)

---

## Task 2: `LearningPolicy`

**Files:**
- Create: `kym/learning/__init__.py`, `kym/learning/policy.py`, `tests/learning/test_policy.py`

**Interfaces:**
- Consumes: `Cell` (`kym.model.cell`), `Attribute` (`kym.model.attribute`), `AttributeKind` (`kym.model.enums`), `Provenance` (`kym.model.provenance`).
- Produces: `LearningPolicy` with `locked_sources: set[str]`, `gameplay_writable_kinds: set[AttributeKind] | None`, `may_write(cell, attribute, source) -> bool`. Used by Task 3's `Learner.update_cell`.

- [ ] **Step 1: Create `kym/learning/__init__.py`**

```python
"""Additive, provenance-tracked learning: Learner, LearningPolicy, AmbiguityDetector."""
```

- [ ] **Step 2: Write the failing tests (`tests/learning/test_policy.py`)**

```python
from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import AttributeKind
from kym.model.provenance import Provenance


def test_no_lock_no_kind_restriction_always_writable() -> None:
    policy = LearningPolicy()
    cell = Cell(value_space=["yes", "no"])
    attribute = Attribute(id="a1", value_space=["yes", "no"])
    assert policy.may_write(cell, attribute, source="gameplay") is True


def test_locked_source_blocks_other_sources() -> None:
    policy = LearningPolicy(locked_sources={"SEED:hpo"})
    cell = Cell(
        value_space=["yes", "no"],
        provenance=[Provenance(source="SEED:hpo", value="yes", weight=10.0)],
    )
    attribute = Attribute(id="a1", value_space=["yes", "no"])
    assert policy.may_write(cell, attribute, source="gameplay") is False


def test_locked_source_can_still_write_its_own_cell() -> None:
    policy = LearningPolicy(locked_sources={"SEED:hpo"})
    cell = Cell(
        value_space=["yes", "no"],
        provenance=[Provenance(source="SEED:hpo", value="yes", weight=10.0)],
    )
    attribute = Attribute(id="a1", value_space=["yes", "no"])
    assert policy.may_write(cell, attribute, source="SEED:hpo") is True


def test_gameplay_writable_kinds_blocks_excluded_kind() -> None:
    policy = LearningPolicy(gameplay_writable_kinds={AttributeKind.EXPERIENTIAL})
    cell = Cell(value_space=["yes", "no"])
    attribute = Attribute(id="a1", value_space=["yes", "no"], kind=AttributeKind.OBJECTIVE)
    assert policy.may_write(cell, attribute, source="gameplay") is False


def test_gameplay_writable_kinds_allows_included_kind() -> None:
    policy = LearningPolicy(gameplay_writable_kinds={AttributeKind.EXPERIENTIAL})
    cell = Cell(value_space=["yes", "no"])
    attribute = Attribute(id="a1", value_space=["yes", "no"], kind=AttributeKind.EXPERIENTIAL)
    assert policy.may_write(cell, attribute, source="gameplay") is True


def test_locked_source_bypasses_kind_restriction() -> None:
    policy = LearningPolicy(
        locked_sources={"SEED:hpo"}, gameplay_writable_kinds={AttributeKind.EXPERIENTIAL}
    )
    cell = Cell(value_space=["yes", "no"])
    attribute = Attribute(id="a1", value_space=["yes", "no"], kind=AttributeKind.OBJECTIVE)
    assert policy.may_write(cell, attribute, source="SEED:hpo") is True
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/learning/test_policy.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.learning.policy'`.

- [ ] **Step 4: Implement `kym/learning/policy.py`**

```python
from dataclasses import dataclass, field

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import AttributeKind


@dataclass
class LearningPolicy:
    """Gates who may write to a cell. Ships empty; domains (Phase 2) configure
    locked_sources/gameplay_writable_kinds (e.g. a medical clinical-cell lock).
    See architecture.md section 6.
    """

    locked_sources: set[str] = field(default_factory=set)
    gameplay_writable_kinds: set[AttributeKind] | None = None

    def may_write(self, cell: Cell, attribute: Attribute, source: str) -> bool:
        is_privileged = source in self.locked_sources
        if not is_privileged:
            cell_is_locked = any(p.source in self.locked_sources for p in cell.provenance)
            if cell_is_locked:
                return False
            if (
                self.gameplay_writable_kinds is not None
                and attribute.kind not in self.gameplay_writable_kinds
            ):
                return False
        return True
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/learning/test_policy.py -v`
Expected: PASS (`6 passed`).

- [ ] **Step 6: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 7: Commit**

```bash
git add kym/learning/__init__.py kym/learning/policy.py tests/learning/test_policy.py
git commit -m "feat(learning): add LearningPolicy"
```

---

## Task 3: `Learner.update_cell`

**Files:**
- Modify: `kym/config.py`
- Create: `kym/learning/learner.py`, `tests/learning/test_learner.py`

**Interfaces:**
- Consumes: `KnowledgeStore` (`kym.storage.base`), `LearningPolicy` (Task 2), `Provenance` (`kym.model.provenance`), `LearnerConfig` (this task, added to `kym.config`).
- Produces: `Learner.__init__(store, policy, config)`, `Learner.update_cell(object_id, attribute_id, value, weight, source, obs_id=None) -> None`. Used by Task 4's `record_session`/`retract_source`/`seed` (added to the same class in the next task).

- [ ] **Step 1: Add `LearnerConfig` to `kym/config.py`**

Append after `EngineConfig`:

```python
@dataclass(frozen=True)
class LearnerConfig:
    """Learner-owned config. No fields yet -- reserved for future learner
    knobs (e.g. a count cap) in a later milestone; kept now only to freeze
    Learner.__init__'s signature. See architecture.md section 11.
    """
```

- [ ] **Step 2: Write the failing tests (`tests/learning/test_learner.py`)**

```python
import pytest

from kym.config import LearnerConfig
from kym.learning.learner import Learner
from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.enums import AttributeKind
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


def _learner(store: InMemoryStore, policy: LearningPolicy | None = None) -> Learner:
    return Learner(store=store, policy=policy or LearningPolicy(), config=LearnerConfig())


def _store() -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [Attribute(id="a1", value_space=["yes", "no"])]
    return InMemoryStore(objects=objects, attributes=attributes)


def test_update_cell_materializes_and_appends_provenance() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay", obs_id="obs1")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 3.0}
    assert len(cell.provenance) == 1
    assert cell.provenance[0].source == "gameplay"
    assert cell.provenance[0].value == "yes"
    assert cell.provenance[0].weight == 3.0
    assert cell.provenance[0].obs_id == "obs1"


def test_update_cell_dedups_repeated_obs_id() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay", obs_id="obs1")
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay", obs_id="obs1")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 3.0}
    assert len(cell.provenance) == 1


def test_update_cell_without_obs_id_never_dedups() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay")
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 6.0}
    assert len(cell.provenance) == 2


def test_update_cell_blocked_by_policy_is_silent_noop() -> None:
    store = _store()
    policy = LearningPolicy(gameplay_writable_kinds=set())
    learner = _learner(store, policy)
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {}
    assert cell.provenance == []


def test_update_cell_applies_gamma_forgetting() -> None:
    store = InMemoryStore(
        objects=[Object(id="o1")],
        attributes=[Attribute(id="a1", value_space=["yes", "no"], gamma=0.5)],
    )
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=1.0, source="s1")
    learner.update_cell("o1", "a1", "no", weight=1.0, source="s2")
    cell = store.get_cell("o1", "a1")
    # first write: counts={"yes": 1.0}; second write forgets by 0.5 first:
    # {"yes": 0.5}, then adds "no": 1.0 -> {"yes": 0.5, "no": 1.0}
    assert cell.counts == pytest.approx({"yes": 0.5, "no": 1.0})
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/learning/test_learner.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.learning.learner'`.

- [ ] **Step 4: Implement `kym/learning/learner.py`**

```python
from kym.config import LearnerConfig
from kym.learning.policy import LearningPolicy
from kym.model.provenance import Provenance
from kym.storage.base import KnowledgeStore


class Learner:
    """Additive, provenance-tracked learning over a KnowledgeStore.

    No kernel: record_session reads only session.answers (a plain dict) and
    the caller-supplied outcome.target_object_id, never session.belief
    (invariant 1). See architecture.md section 6.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        policy: LearningPolicy,
        config: LearnerConfig,
    ) -> None:
        self._store = store
        self._policy = policy
        self._config = config

    def update_cell(
        self,
        object_id: str,
        attribute_id: str,
        value: str,
        weight: float,
        source: str,
        obs_id: str | None = None,
    ) -> None:
        cell = self._store.get_cell(object_id, attribute_id)
        if obs_id is not None and any(p.obs_id == obs_id for p in cell.provenance):
            return
        attribute = self._store.get_attribute(attribute_id)
        if not self._policy.may_write(cell, attribute, source):
            return
        counts = {v: c * attribute.gamma for v, c in cell.counts.items()}
        counts[value] = counts.get(value, 0.0) + weight
        provenance = [*cell.provenance, Provenance(source=source, value=value, weight=weight, obs_id=obs_id)]
        cell.counts = counts
        cell.provenance = provenance
        self._store.put_cell(object_id, attribute_id, cell)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/learning/test_learner.py -v`
Expected: PASS (`5 passed`).

- [ ] **Step 6: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 7: Commit**

```bash
git add kym/config.py kym/learning/learner.py tests/learning/test_learner.py
git commit -m "feat(learning): add Learner.update_cell (additive, dedup, gamma-forgetting, policy-gated)"
```

---

## Task 4: `Learner.record_session` + `retract_source`

**Files:**
- Modify: `kym/learning/learner.py`, `tests/learning/test_learner.py`

**Interfaces:**
- Consumes: `Session` (`kym.engine.session`), `SessionOutcome`/`OutcomeStatus` (Task 1), `Learner.update_cell` (Task 3, already implemented — this task adds two more public methods to the same class).
- Produces: `Learner.record_session(session, outcome) -> None`, `Learner.retract_source(source) -> None`. Nothing downstream in this plan consumes these (Task 5 is independent).

- [ ] **Step 1: Write the failing tests (append to `tests/learning/test_learner.py`)**

```python
from kym.engine.session import Session
from kym.kernel.base import BeliefState
from kym.model.cell import Cell
from kym.model.enums import OutcomeStatus, SessionMode
from kym.types import SessionOutcome


class _MarkerBelief(BeliefState):
    pass


def test_record_session_confirmed_learns_onto_target_object() -> None:
    store = _store()
    learner = _learner(store)
    session = Session(
        mode=SessionMode.GUESS,
        belief=_MarkerBelief(),
        answers={"a1": "yes"},
    )
    outcome = SessionOutcome(status=OutcomeStatus.CONFIRMED, target_object_id="o1")
    learner.record_session(session, outcome)
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 1.0}


def test_record_session_corrected_learns_onto_actual_object() -> None:
    store = _store()
    learner = _learner(store)
    session = Session(
        mode=SessionMode.GUESS,
        belief=_MarkerBelief(),
        answers={"a1": "no"},
    )
    outcome = SessionOutcome(status=OutcomeStatus.CORRECTED, target_object_id="o2")
    learner.record_session(session, outcome)
    assert store.get_cell("o2", "a1").counts == {"no": 1.0}
    assert store.get_cell("o1", "a1").counts == {}


def test_record_session_abandoned_learns_nothing() -> None:
    store = _store()
    learner = _learner(store)
    session = Session(
        mode=SessionMode.GUESS,
        belief=_MarkerBelief(),
        answers={"a1": "yes"},
    )
    outcome = SessionOutcome(status=OutcomeStatus.ABANDONED)
    learner.record_session(session, outcome)
    assert store.get_cell("o1", "a1").counts == {}
    assert store.get_cell("o2", "a1").counts == {}


def test_retract_source_no_decay_subtracts_exact_weight() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=5.0, source="SEED:x", obs_id="s1")
    learner.update_cell("o1", "a1", "no", weight=2.0, source="gameplay", obs_id="s2")
    learner.retract_source("SEED:x")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == pytest.approx({"yes": 0.0, "no": 2.0})
    assert len(cell.provenance) == 1
    assert cell.provenance[0].source == "gameplay"


def test_retract_source_with_decay_subtracts_effective_weight() -> None:
    # gamma=0.5: writes in order A(x,1.0), B(y,1.0), A(x,1.0).
    # Effective contributions at time of retraction (N=3):
    #   entry0 (A,x,1.0): eff = 1.0 * 0.5**(3-1-0) = 0.25
    #   entry1 (B,y,1.0): eff = 1.0 * 0.5**(3-1-1) = 0.5
    #   entry2 (A,x,1.0): eff = 1.0 * 0.5**(3-1-2) = 1.0
    # counts before retract: x = 0.25+1.0 = 1.25, y = 0.5
    # retracting A subtracts entry0's and entry2's effective weights from x:
    #   0.25 + 1.0 = 1.25 -> counts["x"] = 1.25 - 1.25 = 0.0
    # y (from B) must be untouched: 0.5
    store = InMemoryStore(
        objects=[Object(id="o1")],
        attributes=[Attribute(id="a1", value_space=["x", "y"], gamma=0.5)],
    )
    learner = _learner(store)
    learner.update_cell("o1", "a1", "x", weight=1.0, source="A", obs_id="w1")
    learner.update_cell("o1", "a1", "y", weight=1.0, source="B", obs_id="w2")
    learner.update_cell("o1", "a1", "x", weight=1.0, source="A", obs_id="w3")
    learner.retract_source("A")
    cell = store.get_cell("o1", "a1")
    assert cell.counts["x"] == pytest.approx(0.0)
    assert cell.counts["y"] == pytest.approx(0.5)
    assert len(cell.provenance) == 1
    assert cell.provenance[0].source == "B"


def test_retract_source_skips_cells_with_no_matching_provenance() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=1.0, source="gameplay", obs_id="w1")
    learner.retract_source("SEED:nonexistent")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 1.0}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/learning/test_learner.py -v`
Expected: FAIL — `AttributeError: 'Learner' object has no attribute 'record_session'` (and `retract_source`).

- [ ] **Step 3: Add `record_session` and `retract_source` to `kym/learning/learner.py`**

Append these two methods to the `Learner` class (after `update_cell`):

```python
    def record_session(self, session: Session, outcome: SessionOutcome) -> None:
        if outcome.status is OutcomeStatus.ABANDONED:
            return
        for attribute_id, answer in session.answers.items():
            self.update_cell(
                outcome.target_object_id,
                attribute_id,
                answer,
                weight=1.0,
                source="gameplay",
                obs_id=f"session:{id(session)}:{attribute_id}",
            )

    def retract_source(self, source: str) -> None:
        for obj in self._store.list_objects():
            for attribute in self._store.list_attributes():
                cell = self._store.get_cell(obj.id, attribute.id)
                matching = [p for p in cell.provenance if p.source == source]
                if not matching:
                    continue
                total = len(cell.provenance)
                counts = dict(cell.counts)
                for i, entry in enumerate(cell.provenance):
                    if entry.source != source:
                        continue
                    effective = entry.weight * (attribute.gamma ** (total - 1 - i))
                    counts[entry.value] = counts.get(entry.value, 0.0) - effective
                cell.counts = counts
                cell.provenance = [p for p in cell.provenance if p.source != source]
                self._store.put_cell(obj.id, attribute.id, cell)
```

Add the required imports at the top of `kym/learning/learner.py`:

```python
from kym.engine.session import Session
from kym.model.enums import OutcomeStatus
from kym.types import SessionOutcome
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/learning/test_learner.py -v`
Expected: PASS (`11 passed`: 5 from Task 3 + 6 new). The decay-correction test
(`test_retract_source_with_decay_subtracts_effective_weight`) is the sharpest
correctness case in this milestone — if it fails, debug the actual formula
(`entry.weight * attribute.gamma ** (total - 1 - i)`), do not adjust the
test's expected values to match a wrong implementation. The hand-computed
expectation in the test's own comment is independently verified correct
(traced by the controller during design).

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Run the full project suite**

Run: `uv run pytest`
Expected: all tests pass. Baseline 101 (Milestones 1.0–1.4) + Task 1 (1 enum
test net + 5 types tests) + Task 2 (6 policy tests) + Task 3+4 (11 learner
tests) = 124. Confirm the actual count.

- [ ] **Step 7: Commit**

```bash
git add kym/learning/learner.py tests/learning/test_learner.py
git commit -m "feat(learning): add Learner.record_session and retract_source (with decay-corrected retraction)"
```

---

## Task 5: `AmbiguityDetector`

**Files:**
- Create: `kym/learning/ambiguity.py`, `tests/learning/test_ambiguity.py`

**Interfaces:**
- Consumes: `KnowledgeStore` (`kym.storage.base`).
- Produces: `AmbiguityDetector.__init__(store)`, `AmbiguityDetector.detect(attribute_id) -> list[str]`. Last piece of this plan; nothing downstream consumes it.

- [ ] **Step 1: Write the failing tests (`tests/learning/test_ambiguity.py`)**

```python
from kym.learning.ambiguity import AmbiguityDetector
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


def _store_with_cells(cells: dict[str, Cell]) -> InMemoryStore:
    objects = [Object(id=oid) for oid in cells]
    attributes = [Attribute(id="a1", value_space=["yes", "no"])]
    store = InMemoryStore(objects=objects, attributes=attributes)
    for object_id, cell in cells.items():
        store.put_cell(object_id, "a1", cell)
    return store


def test_detect_flags_high_confidence_bimodal_cell() -> None:
    # counts {"yes": 4, "no": 4}, N=8, alpha=1, |V|=2 -> mean(yes)=mean(no)=5/10=0.5
    # confidence()=8 >= 4.0 floor; both means >= 0.35 threshold -> ambiguous.
    store = _store_with_cells(
        {"o1": Cell({"yes": 4.0, "no": 4.0}, value_space=["yes", "no"])}
    )
    detector = AmbiguityDetector(store)
    assert detector.detect("a1") == ["o1"]


def test_detect_does_not_flag_converged_cell() -> None:
    # counts {"yes": 20, "no": 0}, N=20 -> mean(yes)=21/22~0.955, mean(no)=1/22~0.045
    # only one value crosses the threshold -> not ambiguous.
    store = _store_with_cells(
        {"o1": Cell({"yes": 20.0, "no": 0.0}, value_space=["yes", "no"])}
    )
    detector = AmbiguityDetector(store)
    assert detector.detect("a1") == []


def test_detect_does_not_flag_low_confidence_cell() -> None:
    # counts {"yes": 1, "no": 1}, N=2 < 4.0 floor -> not enough evidence to trust the shape.
    store = _store_with_cells(
        {"o1": Cell({"yes": 1.0, "no": 1.0}, value_space=["yes", "no"])}
    )
    detector = AmbiguityDetector(store)
    assert detector.detect("a1") == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/learning/test_ambiguity.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.learning.ambiguity'`.

- [ ] **Step 3: Implement `kym/learning/ambiguity.py`**

```python
from kym.storage.base import KnowledgeStore

# ponytail: tunable thresholds for "high-count bimodal". Revisit once real
# data shows what confidence/mean levels actually indicate a genuinely
# ambiguous (vs. merely early-observed) cell.
MIN_CONFIDENCE_FOR_AMBIGUITY = 4.0
AMBIGUITY_MEAN_THRESHOLD = 0.35


class AmbiguityDetector:
    """Flags high-count bimodal cells for an attribute (reword the question
    rather than treat the cell as merely unobserved). See architecture.md
    section 6.
    """

    def __init__(self, store: KnowledgeStore) -> None:
        self._store = store

    def detect(self, attribute_id: str) -> list[str]:
        attribute = self._store.get_attribute(attribute_id)
        flagged = []
        for object_id, cell in self._store.cells_for_attribute(attribute_id):
            if cell.confidence() < MIN_CONFIDENCE_FOR_AMBIGUITY:
                continue
            values_above_threshold = sum(
                1 for v in attribute.value_space if cell.mean(v) >= AMBIGUITY_MEAN_THRESHOLD
            )
            if values_above_threshold >= 2:
                flagged.append(object_id)
        return flagged
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/learning/test_ambiguity.py -v`
Expected: PASS (`3 passed`). If the hand-computed means in the test comments
don't match actual output, recompute by hand using `mean(v) =
(counts.get(v,0)+1.0)/(N+1.0*|value_space|)` (Dirichlet smoothing, α=1.0)
before concluding the implementation is wrong.

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Run the full project suite**

Run: `uv run pytest`
Expected: all tests pass, `0 failed`. Report the exact final count.

- [ ] **Step 7: Commit**

```bash
git add kym/learning/ambiguity.py tests/learning/test_ambiguity.py
git commit -m "feat(learning): add AmbiguityDetector"
```

---

## Done criteria for this plan

- `uv run pytest` green — full suite, `0 failed`.
- `uv run ruff check kym tests` clean.
- `uv run ty check kym` clean.
- `SessionOutcome` requires `target_object_id` for CONFIRMED/CORRECTED/ACCEPTED; `Learner` never touches `session.belief` (invariant #1 preserved).
- `Learner.update_cell` dedups by `obs_id`, gates via `LearningPolicy.may_write`, applies γ-forgetting unconditionally, appends provenance on every actual write.
- `Learner.retract_source` subtracts each retracted entry's *decay-corrected effective weight*, not its raw stored weight — verified by exact arithmetic in `test_retract_source_with_decay_subtracts_effective_weight`.
- `AmbiguityDetector.detect` correctly distinguishes high-confidence-bimodal, converged, and low-confidence cells.
- No domain vocabulary, no I/O, no kernel import anywhere in `kym/learning/`.
