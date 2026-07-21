# kym Milestone 1.3 (NaiveBayesKernel) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix a structural hard-elimination bug in `Cell.mean` (Dirichlet/Laplace smoothing), amend Milestone 1.2's `InferenceKernel` ABC to match the current spec (`is_conclusive`, `summarize`), and implement the default `NaiveBayesKernel` + `SoftLikelihood`.

**Architecture:** Four tasks. Task 1 reworks `kym/model/cell.py` and `kym/storage/memory.py`/`base.py` so `Cell.mean` is a proper, everywhere-positive Dirichlet posterior mean bound to the attribute's `value_space` (fixes: an unmaterialized cell's `mean(v)==0` for every `v`, which silently hard-eliminated any object with a sparse cell). Task 2 amends `kym/kernel/base.py` (`should_stop`→`is_conclusive`, add `summarize`). Task 3 adds `kym/kernel/likelihood.py` (`LikelihoodModel`/`SoftLikelihood`). Task 4 adds `kym/kernel/naive_bayes.py` (`NaiveBayesBelief`/`NaiveBayesKernel`) plus `kym/config.py` (`PRIOR_ALPHA`, `NaiveBayesConfig`).

**Tech Stack:** Python ≥3.12, uv, ruff (`select=ALL`), ty, pytest.

## Global Constraints

- **Toolchain:** uv + ruff + ty + pytest. ruff `select = ["ALL"]`, `ignore = ["D", "COM812", "ISC001", "TC", "A003"]`, `line-length = 100`, `target-version = "py312"`. `per-file-ignores` for `tests/**/*.py`: `S101`, `PLR2004`, `INP001`. ty strict (`possibly-unresolved-reference = "error"`).
- **Layout:** flat `kym/`-at-root (NOT `src/`). `tests/` mirrors, no `__init__.py` under `tests/`.
- **Dirichlet smoothing constant:** `PRIOR_ALPHA: float = 1.0` (Laplace), lives in `kym/config.py`. `Cell.mean(v) = (counts.get(v,0)+α)/(N+α·|value_space|)` for `v in value_space`; `0.0` if `v` is not in `value_space` (structurally impossible, not smoothed).
- **`Cell.confidence()`/`state()` are UNCHANGED in logic** — confidence counts only observed mass `N`, never `α`. Only `mean` changes.
- **`Cell` stays a plain (mutable) dataclass** — gains a required `value_space: list[str]` field, nothing else changes about its mutability.
- **`get_cell` raises `KeyError` for an unknown `attribute_id`** (resolving `attribute_id → Attribute` to bind `value_space` requires this); it still NEVER raises for cell absence (a valid `(object_id, attribute_id)` pair with no materialized entry) — that returns a smoothed ignorance `Cell` bound to the attribute's real `value_space`.
- **`InferenceKernel`'s 6th method is `is_conclusive`** (renamed from `should_stop`, same signature `(self, belief: BeliefState) -> tuple[bool, str]`), plus a 7th new abstract method `summarize(self, belief: BeliefState) -> dict[str, Any]`.
- **`NaiveBayesKernel(store: KnowledgeStore, likelihood: LikelihoodModel, config: NaiveBayesConfig)`** — `store` is required (every method needs `mean(o,v)`, no `InferenceKernel` signature carries a store).
- **`NaiveBayesConfig`** (frozen dataclass, `kym/config.py`): `confidence_threshold: float = 0.9`, `prune_floor: float = 1e-4`, `prior_floor: float = 1e-6`.
- **Two independent positive-factor guarantees for invariant #4 (never hard-eliminate)** — do not conflate them: (a) `prior_floor` in `init_belief` floors the *initial* belief before any cell is read; (b) `α` in `Cell.mean` floors *evidence* derived from cells. Both are required; dropping either reopens hard-elimination from a different angle.
- **`SoftLikelihood.likelihood(stored_value, answer)` dispatch** (token-based, no attribute context available):
  - `answer == "unknown"` → `1.0` for any `stored_value`.
  - `answer in {"probably_yes","probably_no"}` → per the truth table below.
  - otherwise → `0.85` if `answer == stored_value` else `0.15` (covers definite binary AND categorical).
  - Truth table (3 `stored_value`s × 5 answers):

    | stored_value \ answer | yes | probably_yes | unknown | probably_no | no |
    |---|---|---|---|---|---|
    | `yes` | 0.85 | 0.65 | 1.0 | 0.35 | 0.15 |
    | `no` | 0.15 | 0.35 | 1.0 | 0.65 | 0.85 |
    | `not_applicable` | 0.15 | 0.15 | 1.0 | 0.15 | 0.15 |

  - Categorical: `answer == stored_value → 0.85`, `answer == "unknown" → 1.0`, else `→ 0.15`.
  - **Reserved tokens:** `"probably_yes"`, `"probably_no"`, `"unknown"` must never appear in any `Attribute.value_space` (documented constraint, not a runtime check).
- **`information_gain` formula:** `IG = H(belief) − Σ_v P[v]·H(belief|v)`, outer sum over `attribute.value_space` (NOT the response scale), `P[v] = Σ_o belief(o)·mean(o,v)`. IG never uses `likelihood` — only `update` does.
- **`init_belief(candidates, priors)`:** `effective_prior(o) = max(priors.get(o, 0.0), config.prior_floor)` for every `o` in `candidates`, then normalize.
- **`update(belief, attribute_id, answer)`:** for each `o`, `evidence(o) = Σ_v mean(o,v)·likelihood(v,answer)` (sum over `attribute.value_space`); `posterior(o) ∝ belief(o)·evidence(o)`, renormalized. Returns a **new** `NaiveBayesBelief` — never mutates `self` or the input belief.
- **`is_conclusive(belief)`:** `(True, "confident")` if `top_belief > config.confidence_threshold`, else `(False, "")`.
- **`advise_pruning(belief)`:** returns `{o : belief(o) >= config.prune_floor * max(belief)}`; never `None` for NB; non-mutating — the underlying belief retains every candidate forever.
- **`summarize(belief)`:** `{"ranked": [(object_id, prob), ...], "top": (object_id, prob)}`.
- **`result(belief)`:** `KernelResult(ranked=[Candidate(...) sorted desc by score], is_normalized=True, meta={})`.
- **No I/O / network / `print`** anywhere in `kym/`. No domain vocabulary.
- **Commits:** every commit message ends with a `Co-Authored-By: Claude <noreply@anthropic.com>` trailer.

---

## Task 1: `Cell.mean` Dirichlet smoothing (reopens Milestones 1.0/1.1)

**Files:**
- Create: `kym/config.py`
- Modify: `kym/model/cell.py`, `kym/storage/memory.py`, `kym/storage/base.py`, `tests/model/test_cell.py`, `tests/storage/test_memory.py`

**Interfaces:**
- Consumes: `Attribute.value_space` (`kym.model.attribute`, existing).
- Produces: `PRIOR_ALPHA: float` (module constant in `kym.config`); `Cell(counts=..., provenance=..., value_space=...)` — `value_space` is now a required field; `Cell.mean(value: str) -> float` uses smoothing; `InMemoryStore.get_cell` binds `value_space` on the synthesized ignorance cell and raises `KeyError` for an unknown `attribute_id`. Tasks 3/4 read `cell.mean(v)` and rely on it never being exactly 0 for `v in value_space`.

- [ ] **Step 1: Create `kym/config.py`**

```python
"""Shared configuration constants and types for kym."""

PRIOR_ALPHA: float = 1.0
```

- [ ] **Step 2: Write the failing tests — rewrite `tests/model/test_cell.py` entirely**

```python
from kym.model.cell import Cell
from kym.model.enums import CellState


def test_mean_of_missing_value_within_value_space_is_smoothed() -> None:
    cell = Cell({"a": 3.0}, value_space=["a", "b"])
    # (3+1)/(4+2) = 4/6, (0+1)/(4+2) = 1/6
    assert cell.mean("a") == 4 / 6
    assert cell.mean("b") == 1 / 6


def test_mean_of_value_outside_value_space_is_zero() -> None:
    cell = Cell({"yes": 3.0}, value_space=["yes", "no"])
    assert cell.mean("not_applicable") == 0.0


def test_mean_empty_cell_is_uniform_not_zero() -> None:
    cell = Cell(value_space=["yes", "no", "not_applicable"])
    assert cell.mean("yes") == 1 / 3
    assert cell.mean("no") == 1 / 3
    assert cell.mean("not_applicable") == 1 / 3


def test_mean_smoothing_vanishes_with_more_evidence() -> None:
    cell = Cell({"yes": 47.0, "no": 3.0}, value_space=["yes", "no", "not_applicable"])
    assert cell.mean("yes") == 48 / 53


def test_confidence_is_total_observed_count_excluding_alpha() -> None:
    assert Cell({"a": 3.0, "b": 1.0}, value_space=["a", "b"]).confidence() == 4.0
    assert Cell(value_space=["a", "b"]).confidence() == 0.0


def test_state_empty_is_unobserved() -> None:
    assert Cell(value_space=["a", "b"]).state() is CellState.UNOBSERVED


def test_state_low_total_is_unobserved() -> None:
    assert Cell({"a": 0.5}, value_space=["a", "b"]).state() is CellState.UNOBSERVED


def test_state_real_mass_is_observed() -> None:
    assert Cell({"a": 3.0, "b": 1.0}, value_space=["a", "b"]).state() is CellState.OBSERVED


def test_state_na_dominance_checked_first() -> None:
    cell = Cell(
        {"not_applicable": 5.0, "a": 1.0}, value_space=["a", "b", "not_applicable"]
    )
    assert cell.state() is CellState.NOT_APPLICABLE


def test_state_na_minority_is_observed() -> None:
    cell = Cell(
        {"a": 5.0, "not_applicable": 1.0}, value_space=["a", "b", "not_applicable"]
    )
    assert cell.state() is CellState.OBSERVED


def test_state_na_check_is_zero_for_attribute_without_na_in_value_space() -> None:
    # NA-dominance check must not misfire when value_space has no not_applicable slot.
    cell = Cell({"a": 3.0}, value_space=["a", "b"])
    assert cell.mean("not_applicable") == 0.0
    assert cell.state() is CellState.OBSERVED
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/model/test_cell.py -v`
Expected: FAIL — `TypeError: Cell.__init__() missing 1 required positional argument: 'value_space'` (or similar, since `Cell` doesn't have that field yet).

- [ ] **Step 4: Implement `kym/model/cell.py`**

```python
from dataclasses import dataclass, field

from kym.config import PRIOR_ALPHA
from kym.model.enums import CellState
from kym.model.provenance import Provenance

# ponytail: state() thresholds are tunable. They derive CellState from the count
# vector ALONE (a Cell does not know the prior). The prior shape they implicitly
# reference is pinned in 1.1 (prior-on-read) and 1.5 (floor epsilon); revisit
# these defaults once those land.
NA_VALUE = "not_applicable"
NA_DOMINANCE = 0.5
MIN_CONFIDENCE_OBSERVED = 1.0


@dataclass
class Cell:
    """A single (object, attribute) Dirichlet count cell.

    Stores raw counts per value plus an audit trail of provenance. `mean` is a
    Dirichlet posterior mean with a symmetric prior alpha=PRIOR_ALPHA > 0:
    mean(v) = (counts.get(v,0)+alpha) / (N + alpha*|value_space|) for v in
    value_space, so every value has strictly positive mass -- an unobserved
    cell (N=0) reads as UNIFORM (1/|value_space|), never zero. This is what
    prevents hard elimination: `mean` is never 0 for a value the attribute
    actually has, so no object can ever contribute exactly zero evidence.
    `confidence` measures only observed mass N, excluding alpha -- the prior
    is not evidence. See architecture.md sections 2 and 3.
    """

    counts: dict[str, float] = field(default_factory=dict)
    provenance: list[Provenance] = field(default_factory=list)
    value_space: list[str] = field(default_factory=list)

    def mean(self, value: str) -> float:
        if value not in self.value_space:
            return 0.0
        total = self.confidence()
        denominator = total + PRIOR_ALPHA * len(self.value_space)
        return (self.counts.get(value, 0.0) + PRIOR_ALPHA) / denominator

    def confidence(self) -> float:
        return sum(self.counts.values())

    def state(self) -> CellState:
        # Order matters: NA dominance is checked first (architecture.md section 2).
        if self.mean(NA_VALUE) >= NA_DOMINANCE:
            return CellState.NOT_APPLICABLE
        if self.confidence() <= MIN_CONFIDENCE_OBSERVED:
            return CellState.UNOBSERVED
        return CellState.OBSERVED
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/model/test_cell.py -v`
Expected: PASS (`11 passed`).

- [ ] **Step 6: Write the failing tests — update `tests/storage/test_memory.py`**

Replace the whole file's `_store` helper and every `Cell(...)` construction. Full replacement:

```python
import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import CellState
from kym.model.object import Object
from kym.model.prior import Prior
from kym.model.provenance import Provenance
from kym.storage.memory import InMemoryStore

_VALUE_SPACE = ["yes", "no", "not_applicable"]


def _store(priors: dict[str, Prior] | None = None) -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [Attribute(id="a1", value_space=_VALUE_SPACE)]
    return InMemoryStore(objects=objects, attributes=attributes, priors=priors)


def test_get_object_returns_seeded_object() -> None:
    store = _store()
    assert store.get_object("o1").id == "o1"


def test_get_object_raises_key_error_for_unknown_id() -> None:
    store = _store()
    with pytest.raises(KeyError):
        store.get_object("nope")


def test_list_objects_returns_everything_seeded() -> None:
    store = _store()
    assert {o.id for o in store.list_objects()} == {"o1", "o2"}


def test_get_attribute_returns_seeded_attribute() -> None:
    store = _store()
    assert store.get_attribute("a1").id == "a1"


def test_get_attribute_raises_key_error_for_unknown_id() -> None:
    store = _store()
    with pytest.raises(KeyError):
        store.get_attribute("nope")


def test_list_attributes_returns_everything_seeded() -> None:
    store = _store()
    assert {a.id for a in store.list_attributes()} == {"a1"}


def test_get_priors_returns_seeded_priors() -> None:
    prior = Prior(object_id="o1", weight=2.0)
    store = _store(priors={"o1": prior})
    assert store.get_priors() == {"o1": prior}


def test_get_priors_defaults_to_empty_dict() -> None:
    store = _store()
    assert store.get_priors() == {}


def test_get_cell_absent_returns_ignorance_prior_never_raises() -> None:
    store = _store()
    cell = store.get_cell("o1", "a1")
    assert cell.confidence() == 0.0
    assert cell.state() is CellState.UNOBSERVED


def test_get_cell_absent_binds_value_space_from_attribute() -> None:
    store = _store()
    cell = store.get_cell("o1", "a1")
    assert cell.value_space == _VALUE_SPACE
    assert cell.mean("yes") == 1 / 3  # uniform, not zero


def test_get_cell_raises_key_error_for_unknown_attribute_id() -> None:
    store = _store()
    with pytest.raises(KeyError):
        store.get_cell("o1", "nope")


def test_put_cell_then_get_cell_round_trips_counts_and_provenance() -> None:
    store = _store()
    prov = Provenance(source="seed", value="yes", weight=3.0)
    original = Cell(counts={"yes": 3.0}, provenance=[prov], value_space=_VALUE_SPACE)
    store.put_cell("o1", "a1", original)
    retrieved = store.get_cell("o1", "a1")
    assert retrieved.counts == {"yes": 3.0}
    assert retrieved.provenance == [prov]


def test_put_cell_overwrites_not_merges() -> None:
    store = _store()
    store.put_cell("o1", "a1", Cell(counts={"yes": 1.0}, value_space=_VALUE_SPACE))
    store.put_cell("o1", "a1", Cell(counts={"no": 5.0}, value_space=_VALUE_SPACE))
    assert store.get_cell("o1", "a1").counts == {"no": 5.0}


def test_get_cell_is_scoped_per_object_and_attribute() -> None:
    store = _store()
    store.put_cell("o1", "a1", Cell(counts={"yes": 1.0}, value_space=_VALUE_SPACE))
    assert store.get_cell("o2", "a1").confidence() == 0.0


def test_cells_for_attribute_yields_one_entry_per_object() -> None:
    store = _store()
    pairs = list(store.cells_for_attribute("a1"))
    assert {object_id for object_id, _ in pairs} == {"o1", "o2"}


def test_cells_for_attribute_uses_ignorance_prior_for_unmaterialized_objects() -> None:
    store = _store()
    store.put_cell("o1", "a1", Cell(counts={"yes": 4.0}, value_space=_VALUE_SPACE))
    pairs = dict(store.cells_for_attribute("a1"))
    assert pairs["o1"].confidence() == 4.0
    assert pairs["o2"].confidence() == 0.0
    assert pairs["o2"].state() is CellState.UNOBSERVED


def test_bulk_put_materializes_multiple_cells() -> None:
    store = _store()
    store.bulk_put(
        [
            ("o1", "a1", Cell(counts={"yes": 2.0}, value_space=_VALUE_SPACE)),
            ("o2", "a1", Cell(counts={"no": 1.0}, value_space=_VALUE_SPACE)),
        ]
    )
    assert store.get_cell("o1", "a1").counts == {"yes": 2.0}
    assert store.get_cell("o2", "a1").counts == {"no": 1.0}


def test_bulk_put_is_not_the_dataset_ingestion_path() -> None:
    # bulk_put is a raw restore: it does not append provenance or apply any
    # policy gate. A Cell with no provenance round-trips with none.
    store = _store()
    store.bulk_put([("o1", "a1", Cell(counts={"yes": 1.0}, value_space=_VALUE_SPACE))])
    assert store.get_cell("o1", "a1").provenance == []
```

- [ ] **Step 7: Run tests to verify they fail**

Run: `uv run pytest tests/storage/test_memory.py -v`
Expected: FAIL — `test_get_cell_absent_binds_value_space_from_attribute` and `test_get_cell_raises_key_error_for_unknown_attribute_id` fail (the two new behaviors); others may pass already or fail on the missing `value_space` argument depending on `Cell`'s current state (should already be fixed by Step 4, so likely only the two new tests fail).

- [ ] **Step 8: Implement the `get_cell` change in `kym/storage/memory.py`**

Modify only the `get_cell` method (leave everything else unchanged):

```python
    def get_cell(self, object_id: str, attribute_id: str) -> Cell:
        cell = self._cells.get((object_id, attribute_id))
        if cell is not None:
            return cell
        attribute = self._attributes[attribute_id]
        return Cell(value_space=attribute.value_space)
```

- [ ] **Step 9: Update the `get_cell` docstring in `kym/storage/base.py`**

Change the `get_cell` abstract method's docstring to:

```python
    @abstractmethod
    def get_cell(self, object_id: str, attribute_id: str) -> Cell:
        """Return the Cell at (object_id, attribute_id).

        Never raises for an absent cell; absence synthesizes the ignorance
        prior (a fresh Cell bound to the attribute's value_space, so its mean
        is uniform, not zero). Raises KeyError if attribute_id is unknown
        (needed to resolve value_space) -- this is schema-lookup error
        behavior, consistent with get_object/get_attribute, and distinct from
        cell absence.
        """
```

- [ ] **Step 10: Run tests to verify they pass**

Run: `uv run pytest tests/storage/test_memory.py -v`
Expected: PASS (`18 passed`).

- [ ] **Step 11: Verify tooling is clean and run full suite**

Run: `uv run ruff check kym tests && uv run ty check kym && uv run pytest`
Expected: no ruff/ty errors; full suite passes at `48 passed` (baseline `44` before this task, `+2` from `test_cell.py` growing 9→11, `+2` from `test_memory.py` growing 16→18).

- [ ] **Step 12: Commit**

```bash
git add kym/config.py kym/model/cell.py kym/storage/memory.py kym/storage/base.py tests/model/test_cell.py tests/storage/test_memory.py
git commit -m "fix(model): Dirichlet-smooth Cell.mean to prevent hard elimination via unobserved cells"
```

(remember the `Co-Authored-By: Claude <noreply@anthropic.com>` trailer)

---

## Task 2: Amend `InferenceKernel` ABC (`should_stop` → `is_conclusive`, add `summarize`)

**Files:**
- Modify: `kym/kernel/base.py`
- Modify: `tests/kernel/test_kernel_base.py` (add one test; the 5 existing tests need no changes — none reference `should_stop` by name)

**Interfaces:**
- Consumes: nothing new.
- Produces: `InferenceKernel` now has `is_conclusive(self, belief: BeliefState) -> tuple[bool, str]` (renamed) and `summarize(self, belief: BeliefState) -> dict[str, Any]` (new abstract method). Task 4's `NaiveBayesKernel` implements both.

This task is a rename (`should_stop`→`is_conclusive`) plus an addition
(`summarize`) — a mechanical ABC edit, not new behavior driven by a failing
test. There is no single stub that produces a meaningful RED for "missing
`summarize`" against the *pre-rename* ABC: any stub either already fully
implements the current 6 methods (instantiates fine, no error to catch) or
is missing `should_stop` under its *old* name (raises `TypeError` for the
wrong reason). So this task implements first, then writes a confirmatory
test — legitimate for a rename+extend change, not every test needs to fail
first.

- [ ] **Step 1: Implement the rename and new method in `kym/kernel/base.py`**

Change `should_stop` to `is_conclusive` (keep the same signature and body), and add `summarize` as a new abstract method:

```python
    @abstractmethod
    def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]:
        """Whether the belief alone is conclusive, and why (belief-based
        stop only -- exhaustion is judged by the engine, not the kernel).
        """

    @abstractmethod
    def advise_pruning(self, belief: BeliefState) -> set[str] | None:
        """Candidate ids safe to drop from consideration, or None to prune nothing."""

    @abstractmethod
    def summarize(self, belief: BeliefState) -> dict[str, Any]:
        """Serialize an opaque belief into a plain dict, for debug/ only."""
```

Also add `from typing import Any` to the top of the file if not already present, and update the class docstring's method list if it enumerates them.

- [ ] **Step 2: Run the existing suite to confirm nothing broke**

Run: `uv run pytest tests/kernel/test_kernel_base.py -v`
Expected: PASS (`5 passed` — the existing tests, unaffected by the rename since none reference `should_stop`/`is_conclusive` by name).

- [ ] **Step 3: Write the confirmatory test (append to `tests/kernel/test_kernel_base.py`) proving `summarize` is individually enforced**

```python
def test_inference_kernel_subclass_missing_summarize_cannot_be_instantiated() -> None:
    class AlmostCompleteKernel(InferenceKernel):
        def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState:
            raise NotImplementedError

        def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState:
            raise NotImplementedError

        def information_gain(self, attribute_id: str, belief: BeliefState) -> float:
            raise NotImplementedError

        def result(self, belief: BeliefState) -> KernelResult:
            raise NotImplementedError

        def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]:
            raise NotImplementedError

        def advise_pruning(self, belief: BeliefState) -> set[str] | None:
            raise NotImplementedError

        # summarize deliberately omitted

    with pytest.raises(TypeError):
        AlmostCompleteKernel()  # type: ignore[abstract]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/kernel/test_kernel_base.py -v`
Expected: PASS (`6 passed`).

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Commit**

```bash
git add kym/kernel/base.py tests/kernel/test_kernel_base.py
git commit -m "feat(kernel): rename should_stop to is_conclusive, add summarize to InferenceKernel"
```

---

## Task 3: `LikelihoodModel` + `SoftLikelihood`

**Files:**
- Create: `kym/kernel/likelihood.py`, `tests/kernel/test_likelihood.py`

**Interfaces:**
- Consumes: nothing beyond stdlib.
- Produces: `LikelihoodModel(ABC)` with abstract `likelihood(self, stored_value: str, answer: str) -> float`; `SoftLikelihood(LikelihoodModel)` concrete. Task 4's `NaiveBayesKernel` takes a `LikelihoodModel` in its constructor and calls `.likelihood(v, answer)`.

- [ ] **Step 1: Write the failing tests (`tests/kernel/test_likelihood.py`)**

```python
import pytest

from kym.kernel.likelihood import SoftLikelihood

_BINARY_TABLE = {
    ("yes", "yes"): 0.85,
    ("yes", "probably_yes"): 0.65,
    ("yes", "unknown"): 1.0,
    ("yes", "probably_no"): 0.35,
    ("yes", "no"): 0.15,
    ("no", "yes"): 0.15,
    ("no", "probably_yes"): 0.35,
    ("no", "unknown"): 1.0,
    ("no", "probably_no"): 0.65,
    ("no", "no"): 0.85,
    ("not_applicable", "yes"): 0.15,
    ("not_applicable", "probably_yes"): 0.15,
    ("not_applicable", "unknown"): 1.0,
    ("not_applicable", "probably_no"): 0.15,
    ("not_applicable", "no"): 0.15,
}


@pytest.mark.parametrize(("stored_value", "answer", "expected"), [
    (sv, a, e) for (sv, a), e in _BINARY_TABLE.items()
])
def test_soft_likelihood_binary_truth_table(
    stored_value: str, answer: str, expected: float
) -> None:
    likelihood = SoftLikelihood()
    assert likelihood.likelihood(stored_value, answer) == expected


def test_soft_likelihood_categorical_match() -> None:
    likelihood = SoftLikelihood()
    assert likelihood.likelihood("red", "red") == 0.85


def test_soft_likelihood_categorical_mismatch() -> None:
    likelihood = SoftLikelihood()
    assert likelihood.likelihood("red", "blue") == 0.15


def test_soft_likelihood_categorical_unknown() -> None:
    likelihood = SoftLikelihood()
    assert likelihood.likelihood("red", "unknown") == 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/kernel/test_likelihood.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.kernel.likelihood'`.

- [ ] **Step 3: Implement `kym/kernel/likelihood.py`**

```python
from abc import ABC, abstractmethod

_MATCH = 0.85
_MISMATCH = 0.15
_HEDGE_TOWARD = 0.65
_HEDGE_AWAY = 0.35
_UNKNOWN = 1.0

_NA = "not_applicable"


class LikelihoodModel(ABC):
    """P(user says `answer` | object's true value is `stored_value`). Soft -- never 0.

    No Attribute/value_space/kind in the signature: dispatch is on the answer
    token alone. This is why "probably_yes"/"probably_no"/"unknown" are
    reserved response-scale tokens that must never appear in any
    Attribute.value_space -- see architecture.md section 11.
    """

    @abstractmethod
    def likelihood(self, stored_value: str, answer: str) -> float: ...


class SoftLikelihood(LikelihoodModel):
    """The default LikelihoodModel.

    Binary hedge scale (yes/probably_yes/unknown/probably_no/no) plus
    categorical (answer == stored_value, or "unknown"). "unknown" always
    contributes no evidence (1.0 for every stored_value). not_applicable
    under any definite or hedged binary answer is treated as an ordinary
    mismatch (0.15) -- it has no polarity to lean toward.
    """

    def likelihood(self, stored_value: str, answer: str) -> float:
        if answer == "unknown":
            return _UNKNOWN
        if answer == "probably_yes":
            return _HEDGE_TOWARD if stored_value == "yes" else _HEDGE_AWAY if stored_value == "no" else _MISMATCH
        if answer == "probably_no":
            return _HEDGE_TOWARD if stored_value == "no" else _HEDGE_AWAY if stored_value == "yes" else _MISMATCH
        return _MATCH if answer == stored_value else _MISMATCH
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/kernel/test_likelihood.py -v`
Expected: PASS (`19 passed`: 15 binary + 4 categorical/unknown).

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors. If ruff flags the long ternary lines, wrap them across multiple lines using standard if/elif/else instead of nested ternaries -- rewrite `likelihood` as:

```python
    def likelihood(self, stored_value: str, answer: str) -> float:
        if answer == "unknown":
            return _UNKNOWN
        if answer == "probably_yes":
            if stored_value == "yes":
                return _HEDGE_TOWARD
            if stored_value == "no":
                return _HEDGE_AWAY
            return _MISMATCH
        if answer == "probably_no":
            if stored_value == "no":
                return _HEDGE_TOWARD
            if stored_value == "yes":
                return _HEDGE_AWAY
            return _MISMATCH
        return _MATCH if answer == stored_value else _MISMATCH
```

- [ ] **Step 6: Commit**

```bash
git add kym/kernel/likelihood.py tests/kernel/test_likelihood.py
git commit -m "feat(kernel): add LikelihoodModel and SoftLikelihood"
```

---

## Task 4: `NaiveBayesKernel` + `NaiveBayesBelief` + `NaiveBayesConfig`

**Files:**
- Modify: `kym/config.py` (add `NaiveBayesConfig`)
- Create: `kym/kernel/naive_bayes.py`, `tests/kernel/test_naive_bayes.py`

**Interfaces:**
- Consumes: `KnowledgeStore` (`kym.storage.base`), `LikelihoodModel` (`kym.kernel.likelihood`, Task 3), `BeliefState`/`Candidate`/`KernelResult`/`InferenceKernel` with `is_conclusive`/`summarize` (`kym.kernel.base`, Task 2), `Cell.mean` smoothing (`kym.model.cell`, Task 1), `PRIOR_ALPHA` (`kym.config`, Task 1).
- Produces: `NaiveBayesBelief(BeliefState)`, `NaiveBayesKernel(InferenceKernel)`. This is the last task of the plan; nothing downstream in this plan consumes it.

- [ ] **Step 1: Add `NaiveBayesConfig` to `kym/config.py`**

Append to the existing file:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class NaiveBayesConfig:
    """Kernel-owned config for NaiveBayesKernel -- not the engine's config."""

    confidence_threshold: float = 0.9
    prune_floor: float = 1e-4
    prior_floor: float = 1e-6
```

- [ ] **Step 2: Write the failing tests (`tests/kernel/test_naive_bayes.py`)**

```python
import math

import pytest

from kym.config import NaiveBayesConfig
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


def _kernel(store: InMemoryStore, config: NaiveBayesConfig | None = None) -> NaiveBayesKernel:
    return NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=config or NaiveBayesConfig())


def _two_object_store() -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [
        Attribute(id="splits", value_space=["yes", "no"]),
        Attribute(id="uniform", value_space=["yes", "no"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    store.put_cell("o1", "splits", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"]))
    store.put_cell("o2", "splits", Cell({"yes": 1.0, "no": 9.0}, value_space=["yes", "no"]))
    # "uniform" doesn't discriminate: both objects look the same on it.
    store.put_cell("o1", "uniform", Cell({"yes": 5.0, "no": 5.0}, value_space=["yes", "no"]))
    store.put_cell("o2", "uniform", Cell({"yes": 5.0, "no": 5.0}, value_space=["yes", "no"]))
    return store


def test_init_belief_normalizes_given_priors() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 3.0, "o2": 1.0})
    result = kernel.result(belief)
    scores = {c.object_id: c.score for c in result.ranked}
    assert scores["o1"] == pytest.approx(0.75)
    assert scores["o2"] == pytest.approx(0.25)


def test_init_belief_floors_missing_or_zero_prior() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0})  # o2 missing
    result = kernel.result(belief)
    scores = {c.object_id: c.score for c in result.ranked}
    assert scores["o2"] > 0.0

    belief_neg = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": -5.0})
    scores_neg = {c.object_id: c.score for c in kernel.result(belief_neg).ranked}
    assert scores_neg["o2"] > 0.0


def test_update_returns_new_belief_and_does_not_mutate_input() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    before = {c.object_id: c.score for c in kernel.result(belief).ranked}
    updated = kernel.update(belief, "splits", "yes")
    assert updated is not belief
    after_original = {c.object_id: c.score for c in kernel.result(belief).ranked}
    assert after_original == before  # input belief unchanged


def test_update_favors_object_matching_answer() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    updated = kernel.update(belief, "splits", "yes")
    scores = {c.object_id: c.score for c in kernel.result(updated).ranked}
    assert scores["o1"] > scores["o2"]


def test_update_never_produces_exact_zero_and_allows_recovery() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    driven_low = kernel.update(belief, "splits", "yes")
    scores_low = {c.object_id: c.score for c in kernel.result(driven_low).ranked}
    assert scores_low["o2"] > 0.0
    recovered = kernel.update(driven_low, "splits", "no")
    scores_recovered = {c.object_id: c.score for c in kernel.result(recovered).ranked}
    assert scores_recovered["o2"] > scores_low["o2"]


def test_update_unknown_answer_is_a_no_op() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 3.0, "o2": 1.0})
    before = {c.object_id: c.score for c in kernel.result(belief).ranked}
    updated = kernel.update(belief, "splits", "unknown")
    after = {c.object_id: c.score for c in kernel.result(updated).ranked}
    assert after["o1"] == pytest.approx(before["o1"])
    assert after["o2"] == pytest.approx(before["o2"])


def test_information_gain_prefers_discriminating_attribute() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    ig_splits = kernel.information_gain("splits", belief)
    ig_uniform = kernel.information_gain("uniform", belief)
    assert ig_splits > ig_uniform
    assert ig_uniform == pytest.approx(0.0, abs=1e-9)


def test_information_gain_is_invariant_to_likelihood_hedge_constants() -> None:
    class DifferentHedgeLikelihood(SoftLikelihood):
        def likelihood(self, stored_value: str, answer: str) -> float:
            if answer in ("probably_yes", "probably_no"):
                return 0.99  # deliberately different from SoftLikelihood's hedges
            return super().likelihood(stored_value, answer)

    store = _two_object_store()
    kernel_a = _kernel(store)
    kernel_b = NaiveBayesKernel(store=store, likelihood=DifferentHedgeLikelihood(), config=NaiveBayesConfig())
    belief = kernel_a.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    assert kernel_a.information_gain("splits", belief) == pytest.approx(
        kernel_b.information_gain("splits", belief)
    )


def test_is_conclusive_above_and_below_threshold() -> None:
    kernel = _kernel(_two_object_store(), NaiveBayesConfig(confidence_threshold=0.9))
    confident_belief = kernel.init_belief({"o1", "o2"}, {"o1": 99.0, "o2": 1.0})
    ok, why = kernel.is_conclusive(confident_belief)
    assert ok is True
    assert why == "confident"

    unsure_belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    ok2, why2 = kernel.is_conclusive(unsure_belief)
    assert ok2 is False
    assert why2 == ""


def test_advise_pruning_keeps_objects_above_floor_and_never_returns_none() -> None:
    kernel = _kernel(_two_object_store(), NaiveBayesConfig(prune_floor=0.5))
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 99.0, "o2": 1.0})
    live = kernel.advise_pruning(belief)
    assert live is not None
    assert "o1" in live
    before = {c.object_id: c.score for c in kernel.result(belief).ranked}
    kernel.advise_pruning(belief)  # calling again must not mutate
    after = {c.object_id: c.score for c in kernel.result(belief).ranked}
    assert after == before


def test_summarize_shape() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 3.0, "o2": 1.0})
    summary = kernel.summarize(belief)
    assert set(summary.keys()) == {"ranked", "top"}
    assert summary["top"][0] == "o1"


def test_result_is_sorted_descending_and_normalized() -> None:
    kernel = _kernel(_two_object_store())
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 3.0})
    result = kernel.result(belief)
    assert result.is_normalized is True
    assert result.ranked[0].object_id == "o2"
    assert result.ranked[0].score > result.ranked[1].score
    assert math.isclose(sum(c.score for c in result.ranked), 1.0)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/kernel/test_naive_bayes.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.kernel.naive_bayes'`.

- [ ] **Step 4: Implement `kym/kernel/naive_bayes.py`**

```python
import math
from dataclasses import dataclass, field
from typing import Any

from kym.config import NaiveBayesConfig
from kym.kernel.base import BeliefState, Candidate, InferenceKernel, KernelResult
from kym.kernel.likelihood import LikelihoodModel
from kym.storage.base import KnowledgeStore


@dataclass
class NaiveBayesBelief(BeliefState):
    """Concrete BeliefState for NaiveBayesKernel: object_id -> normalized belief."""

    scores: dict[str, float] = field(default_factory=dict)


class NaiveBayesKernel(InferenceKernel):
    """The default in-core kernel. Reads cell.mean(value) directly -- no
    parameterize()/KernelParams. See architecture.md section 4.1.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        likelihood: LikelihoodModel,
        config: NaiveBayesConfig,
    ) -> None:
        self._store = store
        self._likelihood = likelihood
        self._config = config

    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState:
        floored = {
            o: max(priors.get(o, 0.0), self._config.prior_floor) for o in candidates
        }
        total = sum(floored.values())
        return NaiveBayesBelief({o: v / total for o, v in floored.items()})

    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        attribute = self._store.get_attribute(attribute_id)
        raw: dict[str, float] = {}
        for object_id, prior_score in belief.scores.items():
            cell = self._store.get_cell(object_id, attribute_id)
            evidence = sum(
                cell.mean(v) * self._likelihood.likelihood(v, answer)
                for v in attribute.value_space
            )
            raw[object_id] = prior_score * evidence
        total = sum(raw.values())
        return NaiveBayesBelief({o: v / total for o, v in raw.items()})

    def information_gain(self, attribute_id: str, belief: BeliefState) -> float:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        attribute = self._store.get_attribute(attribute_id)
        cells = {o: self._store.get_cell(o, attribute_id) for o in belief.scores}
        prior_entropy = _entropy(belief.scores.values())
        expected_conditional = 0.0
        for value in attribute.value_space:
            joint = {o: belief.scores[o] * cells[o].mean(value) for o in belief.scores}
            p_value = sum(joint.values())
            if p_value <= 0.0:
                continue
            conditional = [s / p_value for s in joint.values()]
            expected_conditional += p_value * _entropy(conditional)
        return prior_entropy - expected_conditional

    def result(self, belief: BeliefState) -> KernelResult:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        ranked = sorted(
            (Candidate(object_id=o, score=s) for o, s in belief.scores.items()),
            key=lambda c: c.score,
            reverse=True,
        )
        return KernelResult(ranked=ranked, is_normalized=True, meta={})

    def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        top = max(belief.scores.values())
        if top > self._config.confidence_threshold:
            return True, "confident"
        return False, ""

    def advise_pruning(self, belief: BeliefState) -> set[str] | None:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        top = max(belief.scores.values())
        floor = self._config.prune_floor * top
        return {o for o, s in belief.scores.items() if s >= floor}

    def summarize(self, belief: BeliefState) -> dict[str, Any]:
        assert isinstance(belief, NaiveBayesBelief)  # noqa: S101
        ranked = sorted(belief.scores.items(), key=lambda kv: kv[1], reverse=True)
        return {"ranked": ranked, "top": ranked[0]}


def _entropy(probabilities: object) -> float:
    values = list(probabilities)  # type: ignore[arg-type]
    return -sum(p * math.log2(p) for p in values if p > 0.0)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/kernel/test_naive_bayes.py -v`
Expected: PASS (`12 passed`). If `test_information_gain_prefers_discriminating_attribute` or the invariance test fail on floating-point comparisons, use `pytest.approx` (already used above) — do not change the tested behavior to make it pass.

- [ ] **Step 6: Fix the `_entropy` type hint**

The `object` parameter type in `_entropy` is a placeholder that will fail `ty check`. Replace it:

```python
def _entropy(probabilities: Iterable[float]) -> float:
    return -sum(p * math.log2(p) for p in probabilities if p > 0.0)
```

Add `from collections.abc import Iterable` to the imports at the top of the file.

- [ ] **Step 7: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors. If ruff flags the `assert isinstance(...)` lines as `S101` (assert used) despite them being non-test code, that's expected for a narrowing assert on an opaque `BeliefState` param — this is the one place `kym/` needs a runtime type-narrowing assert to satisfy `ty` that `belief` is the kernel's own concrete subclass; add `# noqa: S101` (already present above) rather than removing the assert.

- [ ] **Step 8: Run the full project suite**

Run: `uv run pytest`
Expected: all tests pass, `0 failed`.

- [ ] **Step 9: Commit**

```bash
git add kym/config.py kym/kernel/naive_bayes.py tests/kernel/test_naive_bayes.py
git commit -m "feat(kernel): add NaiveBayesKernel, the default InferenceKernel implementation"
```

---

## Done criteria for this plan

- `uv run pytest` green — full suite, `0 failed`.
- `uv run ruff check kym tests` clean.
- `uv run ty check kym` clean.
- `Cell.mean` is Dirichlet-smoothed and never returns exactly 0 for a value within `value_space`; `get_cell` binds `value_space` on synthesized ignorance cells and raises `KeyError` for an unknown `attribute_id`.
- `InferenceKernel` has `is_conclusive` (not `should_stop`) and `summarize`.
- `NaiveBayesKernel` implements all 7 `InferenceKernel` methods correctly; `information_gain` never uses `likelihood`; `update`/`init_belief` never produce an exact-zero belief for any candidate.
- No domain vocabulary, no I/O, no kernel/domain coupling beyond `kym.storage`/`kym.model`/`kym.config`.
