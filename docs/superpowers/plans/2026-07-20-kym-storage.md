# kym Milestone 1.1 (Storage) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `kym/storage/` — the `KnowledgeStore` ABC and its `InMemoryStore` implementation — giving `kym` a sparse, prior-on-read persistence layer for `Object`/`Attribute`/`Cell`/`Prior` data.

**Architecture:** `kym/storage/base.py` defines `KnowledgeStore(ABC)`: schema accessors (`get_object`, `list_objects`, `get_attribute`, `list_attributes`, `get_priors`) plus cell I/O (`get_cell`, `put_cell`, `cells_for_attribute`, `bulk_put`). `kym/storage/memory.py` implements it with four dicts: object/attribute/prior schema (fixed at construction) plus a sparse `dict[tuple[str, str], Cell]` for materialized cells only. Absence in the sparse dict is not an error — `get_cell` synthesizes a fresh ignorance-prior `Cell()`. Depends only on `kym.model` (Milestone 1.0, already built).

**Tech Stack:** Python ≥3.12, uv, ruff (`select=ALL`), ty, pytest — same toolchain as Milestone 1.0.

## Global Constraints

Copied verbatim from the spec / `CLAUDE.md` — every task implicitly includes these:

- **Toolchain:** uv + ruff + ty + pytest. ruff `select = ["ALL"]`, `ignore = ["D", "COM812", "ISC001", "TC", "A003"]` (`A003`: `.id`-named parameters/fields shadow the builtin, intentional per `architecture.md`), `line-length = 100`, `target-version = "py312"`. `per-file-ignores` for `tests/**/*.py`: `S101`, `PLR2004`, `INP001`. ty strict (`possibly-unresolved-reference = "error"`).
- **Layout:** `kym/storage/` at repo root (flat, NOT `src/`). `tests/storage/` mirrors, no `__init__.py` in `tests/`.
- **Dependency direction (invariant 2):** `kym/storage/*.py` imports only `kym.model` and stdlib (`abc`, `collections.abc`). No kernel, engine, learning, or domain imports — none of those packages exist yet.
- **Prior-on-read (invariant 5):** `get_cell` NEVER raises and NEVER returns anything but a `Cell` — absence synthesizes a fresh `Cell()` (empty counts/provenance), which already reads as `confidence()==0.0`, `state()==UNOBSERVED` per the Milestone 1.0 `Cell` implementation.
- **Counts, not parameterizations (invariant 3):** storage passes `Cell` objects through unmodified; it never computes or caches a mean/parameterization.
- **Unknown-id lookups:** `get_object`/`get_attribute` raise `KeyError` for an id not in the schema — standard idiom, contrasts with `get_cell`'s never-raises contract (absence there is meaningful, not an error).
- **Out of scope:** `SeedSource`/`SeedRecord` (Milestone 1.5's job), kernel/engine/learning/debug (later milestones), `SQLiteStore`, all of Phase 2. No domain vocabulary in `kym/`.
- **Conventions:** fully type-annotated; `ABC` for `KnowledgeStore`, plain class (not dataclass — it owns internal dict state, not a value type) for `InMemoryStore`. No I/O / network / `print` anywhere in `kym/`.
- **Commits:** every commit message ends with a `Co-Authored-By: Claude <noreply@anthropic.com>` trailer.

---

## File Structure

| File | Responsibility |
|---|---|
| `kym/storage/__init__.py` | Subpackage marker |
| `kym/storage/base.py` | `KnowledgeStore` ABC — the storage contract, no implementation |
| `tests/storage/test_base.py` | Proves the ABC cannot be instantiated directly |
| `kym/storage/memory.py` | `InMemoryStore(KnowledgeStore)` — dict-backed implementation |
| `tests/storage/test_memory.py` | Full behavioral suite: schema accessors, prior-on-read, round-trip, overwrite, dense iteration, bulk restore |

---

## Task 1: `KnowledgeStore` ABC

**Files:**
- Create: `kym/storage/__init__.py`, `kym/storage/base.py`, `tests/storage/test_base.py`

**Interfaces:**
- Consumes: `Object`, `Attribute`, `Cell`, `Prior` from `kym.model.object`, `kym.model.attribute`, `kym.model.cell`, `kym.model.prior` (all exist from Milestone 1.0).
- Produces: `KnowledgeStore(ABC)` with abstract methods `get_object(object_id: str) -> Object`, `list_objects() -> Iterable[Object]`, `get_attribute(attribute_id: str) -> Attribute`, `list_attributes() -> Iterable[Attribute]`, `get_cell(object_id: str, attribute_id: str) -> Cell`, `put_cell(object_id: str, attribute_id: str, cell: Cell) -> None`, `cells_for_attribute(attribute_id: str) -> Iterable[tuple[str, Cell]]`, `get_priors() -> dict[str, Prior]`, `bulk_put(cells: Iterable[tuple[str, str, Cell]]) -> None`. Used by Task 2 (`InMemoryStore` implements all nine).

- [ ] **Step 1: Create `kym/storage/__init__.py`**

```python
"""Sparse, prior-on-read persistence for the knowledge base: objects, attributes, cells, priors."""
```

- [ ] **Step 2: Write the failing test (`tests/storage/test_base.py`)**

```python
import pytest

from kym.storage.base import KnowledgeStore


def test_knowledge_store_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        KnowledgeStore()  # type: ignore[abstract]
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/storage/test_base.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.storage.base'`.

- [ ] **Step 4: Implement `kym/storage/base.py`**

```python
from abc import ABC, abstractmethod
from collections.abc import Iterable

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.model.prior import Prior


class KnowledgeStore(ABC):
    """The storage contract: objects, attributes, cells, priors.

    Stores raw Dirichlet counts, never kernel parameterizations (invariant 3).
    `get_cell` never raises and never returns anything but a Cell: an absent
    cell reads back as a fresh ignorance-prior Cell() (invariant 5). Schema
    lookups (`get_object`/`get_attribute`) raise KeyError for an unknown id —
    absence there is an error, unlike cell absence. See architecture.md
    section 3.
    """

    @abstractmethod
    def get_object(self, object_id: str) -> Object:
        """Return the Object for `object_id`. Raises KeyError if unknown."""

    @abstractmethod
    def list_objects(self) -> Iterable[Object]:
        """Return every Object in the store's schema."""

    @abstractmethod
    def get_attribute(self, attribute_id: str) -> Attribute:
        """Return the Attribute for `attribute_id`. Raises KeyError if unknown."""

    @abstractmethod
    def list_attributes(self) -> Iterable[Attribute]:
        """Return every Attribute in the store's schema."""

    @abstractmethod
    def get_cell(self, object_id: str, attribute_id: str) -> Cell:
        """Return the Cell at (object_id, attribute_id).

        Never raises for an absent cell; absence synthesizes the ignorance
        prior (a fresh, empty Cell).
        """

    @abstractmethod
    def put_cell(self, object_id: str, attribute_id: str, cell: Cell) -> None:
        """Materialize (or overwrite) the Cell at (object_id, attribute_id)."""

    @abstractmethod
    def cells_for_attribute(self, attribute_id: str) -> Iterable[tuple[str, Cell]]:
        """Yield (object_id, Cell) for every object in the schema.

        Dense at this boundary: objects with no materialized cell yield the
        ignorance prior, same as get_cell would.
        """

    @abstractmethod
    def get_priors(self) -> dict[str, Prior]:
        """Return the store's object_id -> Prior mapping."""

    @abstractmethod
    def bulk_put(self, cells: Iterable[tuple[str, str, Cell]]) -> None:
        """Materialize many (object_id, attribute_id, Cell) triples at once.

        Raw restore of already-materialized cells (e.g. snapshot reload) —
        NOT the dataset-ingestion path. Dataset ingestion is Learner.seed's
        job (Milestone 1.5), which goes through provenance and the lock
        policy; bulk_put does neither.
        """
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/storage/test_base.py -v`
Expected: PASS (`1 passed`).

- [ ] **Step 6: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 7: Commit**

```bash
git add kym/storage/__init__.py kym/storage/base.py tests/storage/test_base.py
git commit -m "feat(storage): add KnowledgeStore ABC"
```

(remember the `Co-Authored-By: Claude <noreply@anthropic.com>` trailer)

---

## Task 2: `InMemoryStore` — full implementation

`InMemoryStore` is one small class whose methods all share the same internal
dicts (`_objects`, `_attributes`, `_priors`, `_cells`) — none of its methods
are independently reviewable from the others, so this task builds and tests
the whole class, in four genuine RED→GREEN cycles (schema accessors, then
cell get/put, then dense iteration, then bulk restore), each committed
separately.

**Files:**
- Create: `kym/storage/memory.py`, `tests/storage/test_memory.py`

**Interfaces:**
- Consumes: `KnowledgeStore` from `kym.storage.base` (Task 1); `Object`, `Attribute`, `Prior`, `Cell`, `Provenance`, `CellState` from `kym.model`.
- Produces: `InMemoryStore(KnowledgeStore)` — the only concrete store in Milestone 1.1. Nothing beyond this task consumes it yet (Milestone 1.2 onward will).

### Cycle A — construction and schema accessors

- [ ] **Step 1: Write the failing tests (`tests/storage/test_memory.py`)**

```python
import pytest

from kym.model.attribute import Attribute
from kym.model.object import Object
from kym.model.prior import Prior
from kym.storage.memory import InMemoryStore


def _store(priors: dict[str, Prior] | None = None) -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [Attribute(id="a1", value_space=["yes", "no", "not_applicable"])]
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/storage/test_memory.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.storage.memory'`.

- [ ] **Step 3: Implement `kym/storage/memory.py`**

Write the full class now, including the `_cells` field and the `get_cell`/`put_cell`/`cells_for_attribute`/`bulk_put` method bodies — they're needed for the class to be structurally complete, and Cycles B–D below write their own tests for them before this task is done. Cycle A's tests only exercise the schema-accessor methods.

```python
from collections.abc import Iterable

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.model.prior import Prior
from kym.storage.base import KnowledgeStore


class InMemoryStore(KnowledgeStore):
    """Dict-backed KnowledgeStore. Schema is fixed at construction; only
    Cell data mutates afterward via put_cell/bulk_put.
    """

    def __init__(
        self,
        objects: Iterable[Object],
        attributes: Iterable[Attribute],
        priors: dict[str, Prior] | None = None,
    ) -> None:
        self._objects: dict[str, Object] = {o.id: o for o in objects}
        self._attributes: dict[str, Attribute] = {a.id: a for a in attributes}
        self._priors: dict[str, Prior] = dict(priors) if priors is not None else {}
        self._cells: dict[tuple[str, str], Cell] = {}

    def get_object(self, object_id: str) -> Object:
        return self._objects[object_id]

    def list_objects(self) -> Iterable[Object]:
        return list(self._objects.values())

    def get_attribute(self, attribute_id: str) -> Attribute:
        return self._attributes[attribute_id]

    def list_attributes(self) -> Iterable[Attribute]:
        return list(self._attributes.values())

    def get_cell(self, object_id: str, attribute_id: str) -> Cell:
        return self._cells.get((object_id, attribute_id), Cell())

    def put_cell(self, object_id: str, attribute_id: str, cell: Cell) -> None:
        self._cells[(object_id, attribute_id)] = cell

    def cells_for_attribute(self, attribute_id: str) -> Iterable[tuple[str, Cell]]:
        return [
            (object_id, self.get_cell(object_id, attribute_id))
            for object_id in self._objects
        ]

    def get_priors(self) -> dict[str, Prior]:
        return dict(self._priors)

    def bulk_put(self, cells: Iterable[tuple[str, str, Cell]]) -> None:
        for object_id, attribute_id, cell in cells:
            self._cells[(object_id, attribute_id)] = cell
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/storage/test_memory.py -v`
Expected: PASS (`8 passed`).

- [ ] **Step 5: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 6: Commit**

```bash
git add kym/storage/memory.py tests/storage/test_memory.py
git commit -m "feat(storage): add InMemoryStore with schema accessors"
```

(remember the `Co-Authored-By: Claude <noreply@anthropic.com>` trailer on every commit in this task)

### Cycle B — `get_cell` / `put_cell`: prior-on-read and round-trip

The implementation already exists (Step 3 above wrote the whole class) — this
cycle adds the tests that pin its contract. Genuinely run them and confirm
they pass against real behavior; do not assume.

- [ ] **Step 1: Append tests to `tests/storage/test_memory.py`**

```python
from kym.model.cell import Cell
from kym.model.enums import CellState
from kym.model.provenance import Provenance


def test_get_cell_absent_returns_ignorance_prior_never_raises() -> None:
    store = _store()
    cell = store.get_cell("o1", "a1")
    assert cell.confidence() == 0.0
    assert cell.state() is CellState.UNOBSERVED


def test_put_cell_then_get_cell_round_trips_counts_and_provenance() -> None:
    store = _store()
    prov = Provenance(source="seed", value="yes", weight=3.0)
    original = Cell(counts={"yes": 3.0}, provenance=[prov])
    store.put_cell("o1", "a1", original)
    retrieved = store.get_cell("o1", "a1")
    assert retrieved.counts == {"yes": 3.0}
    assert retrieved.provenance == [prov]


def test_put_cell_overwrites_not_merges() -> None:
    store = _store()
    store.put_cell("o1", "a1", Cell(counts={"yes": 1.0}))
    store.put_cell("o1", "a1", Cell(counts={"no": 5.0}))
    assert store.get_cell("o1", "a1").counts == {"no": 5.0}


def test_get_cell_is_scoped_per_object_and_attribute() -> None:
    store = _store()
    store.put_cell("o1", "a1", Cell(counts={"yes": 1.0}))
    assert store.get_cell("o2", "a1").confidence() == 0.0
```

- [ ] **Step 2: Run tests to verify they pass**

Run: `uv run pytest tests/storage/test_memory.py -v`
Expected: PASS (`12 passed` total: 8 from Cycle A + 4 new). If any of the 4 new tests fail, the `get_cell`/`put_cell` bodies from Step 3 of Cycle A have a bug — fix `kym/storage/memory.py`, not the tests.

- [ ] **Step 3: Commit**

```bash
git add tests/storage/test_memory.py
git commit -m "test(storage): cover get_cell/put_cell prior-on-read and round-trip"
```

### Cycle C — `cells_for_attribute`: dense iteration

- [ ] **Step 1: Append tests to `tests/storage/test_memory.py`**

```python
def test_cells_for_attribute_yields_one_entry_per_object() -> None:
    store = _store()
    pairs = list(store.cells_for_attribute("a1"))
    assert {object_id for object_id, _ in pairs} == {"o1", "o2"}


def test_cells_for_attribute_uses_ignorance_prior_for_unmaterialized_objects() -> None:
    store = _store()
    store.put_cell("o1", "a1", Cell(counts={"yes": 4.0}))
    pairs = dict(store.cells_for_attribute("a1"))
    assert pairs["o1"].confidence() == 4.0
    assert pairs["o2"].confidence() == 0.0
    assert pairs["o2"].state() is CellState.UNOBSERVED
```

- [ ] **Step 2: Run tests to verify they pass**

Run: `uv run pytest tests/storage/test_memory.py -v`
Expected: PASS (`14 passed` total). If either fails, fix `cells_for_attribute` in `kym/storage/memory.py`.

- [ ] **Step 3: Commit**

```bash
git add tests/storage/test_memory.py
git commit -m "test(storage): cover cells_for_attribute dense iteration"
```

### Cycle D — `bulk_put`: multi-cell restore

- [ ] **Step 1: Append tests to `tests/storage/test_memory.py`**

```python
def test_bulk_put_materializes_multiple_cells() -> None:
    store = _store()
    store.bulk_put(
        [
            ("o1", "a1", Cell(counts={"yes": 2.0})),
            ("o2", "a1", Cell(counts={"no": 1.0})),
        ]
    )
    assert store.get_cell("o1", "a1").counts == {"yes": 2.0}
    assert store.get_cell("o2", "a1").counts == {"no": 1.0}


def test_bulk_put_is_not_the_dataset_ingestion_path() -> None:
    # bulk_put is a raw restore: it does not append provenance or apply any
    # policy gate. A Cell with no provenance round-trips with none.
    store = _store()
    store.bulk_put([("o1", "a1", Cell(counts={"yes": 1.0}))])
    assert store.get_cell("o1", "a1").provenance == []
```

- [ ] **Step 2: Run tests to verify they pass**

Run: `uv run pytest tests/storage/test_memory.py -v`
Expected: PASS (`16 passed` total). If either fails, fix `bulk_put` in `kym/storage/memory.py`.

- [ ] **Step 3: Verify tooling is clean (final check for the whole task)**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 4: Run the full project suite (Milestone 1.1 exit check)**

Run: `uv run pytest`
Expected: all tests across `tests/` pass (`22` from Milestone 1.0 + `17` from `tests/storage/` [1 in `test_base.py` + 16 in `test_memory.py`] = `39 passed`).

- [ ] **Step 5: Commit**

```bash
git add tests/storage/test_memory.py
git commit -m "test(storage): cover bulk_put multi-cell restore"
```

---

## Done criteria for this plan

- `uv run pytest` green — `39 passed` (22 model + 17 storage).
- `uv run ruff check kym tests` clean.
- `uv run ty check kym` clean.
- `kym/storage/base.py` and `kym/storage/memory.py` import only `kym.model` and stdlib (invariant 2).
- `get_cell` never raises, absence reads as `Cell()` / `CellState.UNOBSERVED` (invariant 5).
- `Cell` objects pass through storage unmodified — no parameterization computed or cached (invariant 3).
- No domain vocabulary, no I/O, no kernel/engine/learning coupling in `kym/storage/`.
