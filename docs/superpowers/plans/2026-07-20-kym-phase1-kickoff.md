# kym Phase 1 Kickoff (Scaffold + Milestone 1.0 Model) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up the `kym` project toolchain (uv + ruff + ty + pytest) and implement Milestone 1.0 — the domain-agnostic data model (`kym/model/`): `Object`, `Attribute`, `Cell`, `Prior`, `Provenance`, `Predicate`, and enums.

**Architecture:** Flat `kym/`-at-root package (per `architecture.md` §9, not `src/`), built with the `uv_build` backend so it installs editable and can later register a console script. Value types are dataclasses; `Predicate` is an `ABC`. `Cell` stores raw Dirichlet counts + provenance and derives mean/confidence/state from the count vector alone (no kernel/domain coupling, counts-not-parameterizations). Dependencies point one way only.

**Tech Stack:** Python ≥3.12, uv, ruff (`select=ALL`), ty, pytest.

## Global Constraints

Copied verbatim from the spec / `CLAUDE.md` — every task implicitly includes these:

- **Python:** `requires-python = ">=3.12"`.
- **Toolchain:** uv + ruff + ty + pytest. ruff `select = ["ALL"]`, `ignore = ["D", "COM812", "ISC001", "TC", "A003"]` (`A003`: entity `.id` fields intentionally shadow the builtin per `architecture.md`; `TC`: TYPE_CHECKING imports clash with dataclass field annotations), `line-length = 100`, `target-version = "py312"`. ty strict (`possibly-unresolved-reference = "error"`). Tests get `per-file-ignores` for `S101`, `PLR2004`, `INP001`.
- **Layout:** `kym/` at repo root (NOT `src/`). `tests/` mirrors `kym/`. No `__init__.py` in `tests/`.
- **Build:** `uv_build` backend, flat layout via `[tool.uv.build-backend] module-root = ""`. `[project.scripts] kym = "kym.cli:main"` declared now; target `kym/cli.py` is unbuilt until Milestone 1.7 (declared-only is fine — entry points resolve at runtime, not install).
- **Conventions:** fully type-annotated; `dataclass` for value types, `ABC` for interfaces; no I/O / network / LLM / `print` anywhere in `kym/`.
- **Invariants (architecture §8) reachable in 1.0:** no domain vocabulary in `kym/`; `Cell` stores counts only (never a kernel parameterization); every `Cell` carries a `provenance` list (provenance-always).
- **Lazy-code check:** non-trivial logic (here, `Cell.state`) is covered by a `test_*.py` (the permitted alternative to a `__main__` self-check — `__main__` asserts would trip ruff `S101`).
- **Commits:** every commit message ends with a `Co-Authored-By: Claude <noreply@anthropic.com>` trailer.

---

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml` | Project metadata, `uv_build` flat-layout config, `[project.scripts]`, ruff/ty/pytest config, dependency groups |
| `.gitignore` | Python + uv ignores |
| `kym/__init__.py` | Package marker + docstring |
| `kym/model/__init__.py` | Subpackage marker |
| `tests/test_smoke.py` | Proves the test harness + editable `import kym` works |
| `kym/model/enums.py` | `AttributeKind`, `CellState` |
| `tests/model/test_enums.py` | enum membership |
| `kym/model/provenance.py` | `Provenance` frozen value record |
| `kym/model/prior.py` | `Prior` frozen value record |
| `tests/model/test_provenance.py`, `tests/model/test_prior.py` | construction, equality, defaults |
| `kym/model/predicate.py` | `Predicate` ABC + `AnswerEquals` primitive |
| `tests/model/test_predicate.py` | `holds` true/false/absent |
| `kym/model/object.py` | `Object` dataclass |
| `tests/model/test_object.py` | construction + defaults |
| `kym/model/attribute.py` | `Attribute` dataclass (uses enums + predicate) |
| `tests/model/test_attribute.py` | construction, defaults, precondition field |
| `kym/model/cell.py` | `Cell` + `mean`/`confidence`/`state` + state thresholds (uses enums + provenance) |
| `tests/model/test_cell.py` | mean/confidence math + three-way `state` derivation |

---

## Task 1: Project scaffolding

> **Bootstrap already done by controller:** `uv init --bare --name kym --python 3.12` (created a minimal `pyproject.toml`) and `git init -b main` (repo on `main`, nothing committed yet). The implementer customizes the existing `pyproject.toml` to the target below and creates the remaining files.

**Files:**
- Modify: `pyproject.toml` (exists, minimal — replace its contents), `CLAUDE.md` (Commands section)
- Create: `.gitignore`, `kym/__init__.py`, `kym/model/__init__.py`, `tests/test_smoke.py`

**Interfaces:**
- Consumes: nothing.
- Produces: an importable `kym` package and `kym.model` subpackage; a green `uv` environment with ruff/ty/pytest runnable; `uv.lock`. Later tasks `from kym.model.<x> import Y`.

- [ ] **Step 1: Set `pyproject.toml` to the target contents** (replace the minimal file `uv init --bare` generated)

```toml
[project]
name = "kym"
version = "0.1.0"
description = "Know Your Mind — a domain-agnostic probabilistic guessing/recommendation engine."
requires-python = ">=3.12"
dependencies = []

[project.scripts]
kym = "kym.cli:main"

[dependency-groups]
dev = [{ include-group = "lint" }, { include-group = "test" }]
lint = ["ruff", "ty"]
test = ["pytest"]

[build-system]
requires = ["uv_build>=0.8.17,<0.9.0"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-root = ""

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.lint]
# A003: entity `.id` fields intentionally shadow the builtin (architecture.md).
select = ["ALL"]
ignore = ["D", "COM812", "ISC001", "TC", "A003"]

[tool.ruff.lint.per-file-ignores]
"tests/**/*.py" = ["S101", "PLR2004", "INP001"]

[tool.ty.terminal]
error-on-warning = true

[tool.ty.environment]
python-version = "3.12"

[tool.ty.rules]
possibly-unresolved-reference = "error"
unused-ignore-comment = "warn"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create `.gitignore`**

```gitignore
__pycache__/
*.py[cod]
*.so
.env
.venv/
dist/
build/
*.egg-info/
.ruff_cache/
.ty_cache/
.mypy_cache/
.pytest_cache/
```

- [ ] **Step 3: Create `kym/__init__.py`**

```python
"""kym — Know Your Mind: a domain-agnostic probabilistic guessing/recommendation engine."""
```

- [ ] **Step 4: Create `kym/model/__init__.py`**

```python
"""Domain-agnostic data model: objects, attributes, cells, priors, provenance."""
```

- [ ] **Step 5: Create `tests/test_smoke.py`**

```python
import kym


def test_smoke_import_kym() -> None:
    assert kym.__name__ == "kym"
```

- [ ] **Step 6: Update `CLAUDE.md` Commands section**

Replace the whole fenced block under `## Commands (proposed; wire up in Phase 1.0)` with:

```
uv run pytest                      # tests
uv run ty check kym                # type check (must be clean)
uv run ruff check kym tests        # lint (must be clean)
uv run ruff format .               # format
uv run python scripts/toy_seed.py  # end-to-end smoke run on the toy dataset
```

- [ ] **Step 7: Sync environment and verify import**

Run: `uv sync --all-groups && uv run python -c "import kym; print(kym.__file__)"`
Expected: prints a path ending in `kym/__init__.py`; exit 0. (This confirms the flat-layout build + editable install work. `[project.scripts] kym` is declared but its target is unbuilt — install succeeds because entry points resolve at runtime.)

- [ ] **Step 8: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym && uv run pytest`
Expected: ruff reports no errors; ty reports no errors; pytest reports `1 passed`.

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "chore: scaffold kym project (uv + ruff + ty + pytest)"
```

(remember the `Co-Authored-By: Claude <noreply@anthropic.com>` trailer)

---

## Task 2: Enums (`AttributeKind`, `CellState`)

**Files:**
- Create: `kym/model/enums.py`, `tests/model/test_enums.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `AttributeKind` (members `OBJECTIVE`, `EXPERIENTIAL`) and `CellState` (members `OBSERVED`, `NOT_APPLICABLE`, `UNOBSERVED`). Used by Task 6 (`Attribute.kind`) and Task 7 (`Cell.state()` return type).

- [ ] **Step 1: Write the failing test (`tests/model/test_enums.py`)**

```python
from kym.model.enums import AttributeKind, CellState


def test_attribute_kind_members() -> None:
    assert {member.name for member in AttributeKind} == {"OBJECTIVE", "EXPERIENTIAL"}


def test_cell_state_members() -> None:
    assert {member.name for member in CellState} == {
        "OBSERVED",
        "NOT_APPLICABLE",
        "UNOBSERVED",
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/model/test_enums.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.model.enums'`.

- [ ] **Step 3: Implement `kym/model/enums.py`**

```python
from enum import Enum


class AttributeKind(Enum):
    """Whether an attribute is objective (stable) or experiential (drifts).

    Controls the forgetting factor gamma during learning: OBJECTIVE attributes
    do not forget (gamma = 1); EXPERIENTIAL attributes decay so recent evidence
    weighs more. See architecture.md section 6.
    """

    OBJECTIVE = "objective"
    EXPERIENTIAL = "experiential"


class CellState(Enum):
    """The three states a Cell can be in, derived from its count vector.

    See architecture.md section 2.
    """

    OBSERVED = "observed"
    NOT_APPLICABLE = "not_applicable"
    UNOBSERVED = "unobserved"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/model/test_enums.py -v`
Expected: PASS (`2 passed`).

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Commit**

```bash
git add kym/model/enums.py tests/model/test_enums.py
git commit -m "feat(model): add AttributeKind and CellState enums"
```

---

## Task 3: Value records (`Provenance`, `Prior`)

**Files:**
- Create: `kym/model/provenance.py`, `kym/model/prior.py`, `tests/model/test_provenance.py`, `tests/model/test_prior.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `Provenance` frozen dataclass: `source: str`, `value: str`, `weight: float`, `obs_id: str | None = None`, `ts: float = 0.0`. Used by Task 7 (`Cell.provenance` element type).
  - `Prior` frozen dataclass: `object_id: str`, `weight: float = 1.0`, `strata: dict[str, str] | None = None`.

- [ ] **Step 1: Write the failing tests**

`tests/model/test_provenance.py`:
```python
from kym.model.provenance import Provenance


def test_provenance_equality_is_value_based() -> None:
    a = Provenance(source="seed", value="yes", weight=1.0)
    b = Provenance(source="seed", value="yes", weight=1.0)
    assert a == b


def test_provenance_defaults() -> None:
    p = Provenance(source="seed", value="yes", weight=1.0)
    assert p.obs_id is None
    assert p.ts == 0.0
```

`tests/model/test_prior.py`:
```python
from kym.model.prior import Prior


def test_prior_defaults() -> None:
    p = Prior(object_id="o1")
    assert p.weight == 1.0
    assert p.strata is None


def test_prior_equality_is_value_based() -> None:
    assert Prior(object_id="o1") == Prior(object_id="o1")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/model/test_provenance.py tests/model/test_prior.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.model.provenance'`.

- [ ] **Step 3: Implement `kym/model/provenance.py`**

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Provenance:
    """Audit record for a single count contribution to a Cell.

    Every write to a Cell appends one of these (invariant 6: provenance always).
    See architecture.md section 2.
    """

    source: str
    value: str
    weight: float
    obs_id: str | None = None
    ts: float = 0.0
```

- [ ] **Step 4: Implement `kym/model/prior.py`**

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Prior:
    """Per-object prior weight and optional demographic strata.

    See architecture.md section 2. `strata` lets domains (Phase 2) bias priors by
    demographics; the core treats it as opaque data.
    """

    object_id: str
    weight: float = 1.0
    strata: dict[str, str] | None = None
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/model/test_provenance.py tests/model/test_prior.py -v`
Expected: PASS (`4 passed`).

- [ ] **Step 6: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 7: Commit**

```bash
git add kym/model/provenance.py kym/model/prior.py tests/model/test_provenance.py tests/model/test_prior.py
git commit -m "feat(model): add Provenance and Prior value records"
```

---

## Task 4: Predicate (`Predicate` ABC + `AnswerEquals`)

**Files:**
- Create: `kym/model/predicate.py`, `tests/model/test_predicate.py`

**Interfaces:**
- Consumes: `collections.abc.Mapping`.
- Produces:
  - `Predicate` ABC with abstract method `holds(self, answers: Mapping[str, str]) -> bool`.
  - `AnswerEquals(Predicate)` frozen dataclass: `attribute_id: str`, `value: str`. Used by Task 6 (`Attribute.precondition` field type).

- [ ] **Step 1: Write the failing test (`tests/model/test_predicate.py`)**

```python
from kym.model.predicate import AnswerEquals


def test_answer_equals_holds_on_match() -> None:
    assert AnswerEquals("color", "red").holds({"color": "red"}) is True


def test_answer_equals_fails_on_mismatch() -> None:
    assert AnswerEquals("color", "red").holds({"color": "blue"}) is False


def test_answer_equals_fails_when_absent() -> None:
    assert AnswerEquals("color", "red").holds({}) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/model/test_predicate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.model.predicate'`.

- [ ] **Step 3: Implement `kym/model/predicate.py`**

```python
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass


class Predicate(ABC):
    """A gating precondition over answer history.

    An Attribute may carry a `precondition`; the attribute is eligible to be
    asked only while its predicate `holds` against the answers collected so far.
    The engine (Milestone 1.4) is the real consumer; 1.0 only owes the type plus
    the one concrete primitive gating needs. See architecture.md section 5.
    """

    @abstractmethod
    def holds(self, answers: Mapping[str, str]) -> bool: ...


@dataclass(frozen=True)
class AnswerEquals(Predicate):
    """Holds when `attribute_id` has been answered with exactly `value`."""

    attribute_id: str
    value: str

    def holds(self, answers: Mapping[str, str]) -> bool:
        return answers.get(self.attribute_id) == self.value
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/model/test_predicate.py -v`
Expected: PASS (`3 passed`).

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Commit**

```bash
git add kym/model/predicate.py tests/model/test_predicate.py
git commit -m "feat(model): add Predicate ABC and AnswerEquals primitive"
```

---

## Task 5: `Object`

**Files:**
- Create: `kym/model/object.py`, `tests/model/test_object.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `Object` dataclass: `id: str`, `labels: dict[str, str] = field(default_factory=dict)`, `prior_weight: float = 1.0`.

- [ ] **Step 1: Write the failing test (`tests/model/test_object.py`)**

```python
from kym.model.object import Object


def test_object_defaults() -> None:
    o = Object(id="dish1")
    assert o.id == "dish1"
    assert o.labels == {}
    assert o.prior_weight == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/model/test_object.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.model.object'`.

- [ ] **Step 3: Implement `kym/model/object.py`**

```python
from dataclasses import dataclass, field


@dataclass
class Object:
    """A candidate object in the knowledge base (a dish, job, disease, ...).

    See architecture.md section 2. `labels` is free-form metadata (display name,
    tags); `prior_weight` biases this object's ignorance prior.
    """

    id: str
    labels: dict[str, str] = field(default_factory=dict)
    prior_weight: float = 1.0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/model/test_object.py -v`
Expected: PASS (`1 passed`).

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Commit**

```bash
git add kym/model/object.py tests/model/test_object.py
git commit -m "feat(model): add Object value type"
```

---

## Task 6: `Attribute`

**Files:**
- Create: `kym/model/attribute.py`, `tests/model/test_attribute.py`

**Interfaces:**
- Consumes: `AttributeKind` from `kym.model.enums` (Task 2); `Predicate` from `kym.model.predicate` (Task 4).
- Produces: `Attribute` frozen dataclass: `id: str`, `value_space: list[str]`, `kind: AttributeKind = AttributeKind.OBJECTIVE`, `precondition: Predicate | None = None`, `gamma: float = 1.0`.

- [ ] **Step 1: Write the failing test (`tests/model/test_attribute.py`)**

```python
from kym.model.attribute import Attribute
from kym.model.enums import AttributeKind
from kym.model.predicate import AnswerEquals


def test_attribute_defaults() -> None:
    a = Attribute(id="color", value_space=["red", "blue", "not_applicable"])
    assert a.id == "color"
    assert a.value_space == ["red", "blue", "not_applicable"]
    assert a.kind is AttributeKind.OBJECTIVE
    assert a.precondition is None
    assert a.gamma == 1.0


def test_attribute_carries_precondition() -> None:
    pre = AnswerEquals("category", "food")
    a = Attribute(
        id="flavor",
        value_space=["sweet", "not_applicable"],
        precondition=pre,
    )
    assert a.precondition is pre
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/model/test_attribute.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.model.attribute'`.

- [ ] **Step 3: Implement `kym/model/attribute.py`**

```python
from dataclasses import dataclass

from kym.model.enums import AttributeKind
from kym.model.predicate import Predicate


@dataclass(frozen=True)
class Attribute:
    """A question axis with a value space and optional gating precondition.

    `value_space` lists the possible answers and (by convention) includes
    "not_applicable". `kind` controls the forgetting factor gamma during
    learning. `precondition`, if set, gates this attribute behind prior answers.
    See architecture.md section 2.
    """

    id: str
    value_space: list[str]
    kind: AttributeKind = AttributeKind.OBJECTIVE
    precondition: Predicate | None = None
    gamma: float = 1.0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/model/test_attribute.py -v`
Expected: PASS (`2 passed`).

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Commit**

```bash
git add kym/model/attribute.py tests/model/test_attribute.py
git commit -m "feat(model): add Attribute value type"
```

---

## Task 7: `Cell` (counts + mean/confidence/state)

**Files:**
- Create: `kym/model/cell.py`, `tests/model/test_cell.py`

**Interfaces:**
- Consumes: `CellState` from `kym.model.enums` (Task 2); `Provenance` from `kym.model.provenance` (Task 3).
- Produces: `Cell` dataclass with `counts: dict[str, float] = field(default_factory=dict)`, `provenance: list[Provenance] = field(default_factory=list)`, and methods `mean(value: str) -> float`, `confidence() -> float`, `state() -> CellState`. Module constants `NA_VALUE = "not_applicable"`, `NA_DOMINANCE = 0.5`, `MIN_CONFIDENCE_OBSERVED = 1.0`.

- [ ] **Step 1: Write the failing test (`tests/model/test_cell.py`)**

```python
from kym.model.cell import Cell
from kym.model.enums import CellState


def test_mean_of_missing_value_is_zero() -> None:
    assert Cell({"a": 3.0}).mean("zzz") == 0.0


def test_mean_empty_cell_is_zero_no_error() -> None:
    assert Cell().mean("a") == 0.0


def test_mean_is_count_over_total() -> None:
    cell = Cell({"a": 3.0, "b": 1.0})
    assert cell.mean("a") == 0.75
    assert cell.mean("b") == 0.25


def test_confidence_is_total_count() -> None:
    assert Cell({"a": 3.0, "b": 1.0}).confidence() == 4.0
    assert Cell().confidence() == 0.0


def test_state_empty_is_unobserved() -> None:
    assert Cell().state() is CellState.UNOBSERVED


def test_state_low_total_is_unobserved() -> None:
    assert Cell({"a": 0.5}).state() is CellState.UNOBSERVED


def test_state_real_mass_is_observed() -> None:
    assert Cell({"a": 3.0, "b": 1.0}).state() is CellState.OBSERVED


def test_state_na_dominance_checked_first() -> None:
    # NA majority even with otherwise-observable total -> NOT_APPLICABLE
    assert Cell({"not_applicable": 5.0, "a": 1.0}).state() is CellState.NOT_APPLICABLE


def test_state_na_minority_is_observed() -> None:
    assert Cell({"a": 5.0, "not_applicable": 1.0}).state() is CellState.OBSERVED
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/model/test_cell.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.model.cell'`.

- [ ] **Step 3: Implement `kym/model/cell.py`**

```python
from dataclasses import dataclass, field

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

    Stores raw counts per value plus an audit trail of provenance. The mean of
    the counts is the probability; the total is the confidence. State is derived
    from the count vector alone. See architecture.md sections 2 and 3 (stores
    counts, not parameterizations).
    """

    counts: dict[str, float] = field(default_factory=dict)
    provenance: list[Provenance] = field(default_factory=list)

    def mean(self, value: str) -> float:
        total = self.confidence()
        if not total:
            return 0.0
        return self.counts.get(value, 0.0) / total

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

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/model/test_cell.py -v`
Expected: PASS (`9 passed`).

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Run the full suite as the lazy-code check**

Run: `uv run pytest`
Expected: all model tests pass (`22 passed` total across `tests/`).

- [ ] **Step 7: Commit**

```bash
git add kym/model/cell.py tests/model/test_cell.py
git commit -m "feat(model): add Cell with mean/confidence/state derivation"
```

---

## Done criteria for this plan

- `uv run pytest` green (all model tests).
- `uv run ruff check kym tests` clean.
- `uv run ty check kym` clean.
- `CLAUDE.md` Commands section consistent with the installed toolchain.
- No domain vocabulary, no kernel coupling, no I/O in `kym/`; `Cell` stores counts only and carries a `provenance` list (invariants 3 and 6 hold at the 1.0 level).
