# kym SqliteStore Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a persistent, stdlib-only `SqliteStore` implementation of `kym`'s existing `KnowledgeStore` interface, so a `kym` store can survive process exit and be reopened without re-seeding.

**Architecture:** One new file, `kym/storage/sqlite.py`, implementing the `KnowledgeStore` ABC over four SQLite tables (`objects`, `attributes`, `priors`, `cells`). One constructor: `SqliteStore(path, objects=(), attributes=(), priors=None)` — creates tables if absent and upserts any schema rows passed in; a later call with no schema args just opens the existing file. `kym/storage/base.py` and `kym/storage/memory.py` are untouched — this is a new implementation of an existing interface, a sanctioned extension point per `CLAUDE.md`.

**Tech Stack:** Python 3.12 stdlib only (`sqlite3`, `json`) — no new dependency.

## Global Constraints

- `kym/` is frozen: this task adds a new file implementing an existing ABC; it must not modify `kym/storage/base.py`, `kym/storage/memory.py`, or any other existing `kym/` file.
- Preserve `KnowledgeStore` semantics exactly: `get_object`/`get_attribute` raise `KeyError` for unknown ids; `get_cell` never raises for an absent cell (returns the ignorance-prior `Cell` bound to the attribute's `value_space`) and raises `KeyError` only when `attribute_id` itself is unknown; `bulk_put` is raw restore only (no provenance/policy logic — that stays `Learner`'s job).
- `value_space` is never stored per-cell; `get_cell` always rebinds it from the attribute's current schema row, matching `InMemoryStore`.
- Lint (`ruff check kym tests`) and type check (`ty check` per `pyproject.toml`'s `[tool.ty]` config) must stay clean. Line length 100.
- Every new test file follows the existing style in `tests/storage/test_memory.py` — plain `pytest` functions, a small `_store(...)` helper, no fixtures/classes beyond what's already used.

---

### Task 1: `SqliteStore` — schema, constructor, and all `KnowledgeStore` methods

**Files:**
- Create: `kym/storage/sqlite.py`
- Test: `tests/storage/test_sqlite.py`

**Interfaces:**
- Consumes: `kym.storage.base.KnowledgeStore` (ABC to implement), `kym.model.object.Object`, `kym.model.attribute.Attribute`, `kym.model.cell.Cell`, `kym.model.prior.Prior`, `kym.model.provenance.Provenance`, `kym.model.predicate.Predicate`, `kym.model.enums.AttributeKind`.
- Produces: `class SqliteStore(KnowledgeStore)` with constructor
  `SqliteStore(path: str | Path, objects: Iterable[Object] = (), attributes: Iterable[Attribute] = (), priors: dict[str, Prior] | None = None)`.
  This is what Task 2 (parity tests) and the later Vinmec pipeline plan both import and construct directly.

Because `KnowledgeStore` is an `ABC` with 8 abstract methods, a subclass cannot be instantiated until *all* of them are overridden — so this task writes the complete class in one step rather than growing it method-by-method against a half-working instance. The test file below still runs test-by-test against the finished class, one assertion group per method, mirroring `tests/storage/test_memory.py`.

- [ ] **Step 1: Write the failing test file**

```python
# tests/storage/test_sqlite.py
from pathlib import Path

import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import AttributeKind
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.model.prior import Prior
from kym.model.provenance import Provenance
from kym.storage.sqlite import SqliteStore

_VALUE_SPACE = ["yes", "no", "not_applicable"]


def _store(path: Path, priors: dict[str, Prior] | None = None) -> SqliteStore:
    objects = [Object(id="o1"), Object(id="o2", labels={"display": "Object 2"})]
    attributes = [
        Attribute(id="a1", value_space=_VALUE_SPACE),
        Attribute(
            id="a2",
            value_space=["yes", "no"],
            kind=AttributeKind.EXPERIENTIAL,
            precondition=Predicate(clauses=[("a1", {"yes", "no"})]),
            gamma=0.9,
        ),
    ]
    return SqliteStore(path / "store.db", objects=objects, attributes=attributes, priors=priors)


def test_get_object_returns_seeded_object(tmp_path: Path) -> None:
    store = _store(tmp_path)
    obj = store.get_object("o2")
    assert obj.id == "o2"
    assert obj.labels == {"display": "Object 2"}


def test_get_object_raises_key_error_for_unknown_id(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(KeyError):
        store.get_object("nope")


def test_list_objects_returns_everything_seeded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert {o.id for o in store.list_objects()} == {"o1", "o2"}


def test_get_attribute_round_trips_precondition_and_kind(tmp_path: Path) -> None:
    store = _store(tmp_path)
    attribute = store.get_attribute("a2")
    assert attribute.kind is AttributeKind.EXPERIENTIAL
    assert attribute.gamma == 0.9
    assert attribute.precondition == Predicate(clauses=[("a1", {"yes", "no"})])


def test_get_attribute_with_no_precondition_round_trips_none(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.get_attribute("a1").precondition is None


def test_get_attribute_raises_key_error_for_unknown_id(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(KeyError):
        store.get_attribute("nope")


def test_list_attributes_returns_everything_seeded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert {a.id for a in store.list_attributes()} == {"a1", "a2"}


def test_get_priors_returns_seeded_priors(tmp_path: Path) -> None:
    prior = Prior(object_id="o1", weight=2.0, strata={"region": "north"})
    store = _store(tmp_path, priors={"o1": prior})
    assert store.get_priors() == {"o1": prior}


def test_get_priors_defaults_to_empty_dict(tmp_path: Path) -> None:
    assert _store(tmp_path).get_priors() == {}


def test_get_cell_synthesizes_ignorance_prior_for_absent_cell(tmp_path: Path) -> None:
    store = _store(tmp_path)
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {}
    assert cell.value_space == _VALUE_SPACE
    assert cell.mean("yes") == pytest.approx(1 / 3)


def test_get_cell_raises_key_error_for_unknown_attribute(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(KeyError):
        store.get_cell("o1", "nope")


def test_put_cell_then_get_cell_round_trips_counts_and_provenance(tmp_path: Path) -> None:
    store = _store(tmp_path)
    cell = Cell(
        counts={"yes": 4.0, "no": 1.0},
        provenance=[Provenance(source="SEED:test", value="yes", weight=4.0, obs_id="obs-1")],
        value_space=_VALUE_SPACE,
    )
    store.put_cell("o1", "a1", cell)

    reloaded = store.get_cell("o1", "a1")
    assert reloaded.counts == {"yes": 4.0, "no": 1.0}
    assert reloaded.provenance == [
        Provenance(source="SEED:test", value="yes", weight=4.0, obs_id="obs-1")
    ]
    assert reloaded.value_space == _VALUE_SPACE


def test_cells_for_attribute_is_dense_over_all_objects(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.put_cell("o1", "a1", Cell(counts={"yes": 1.0}, value_space=_VALUE_SPACE))
    pairs = dict(store.cells_for_attribute("a1"))
    assert set(pairs) == {"o1", "o2"}
    assert pairs["o1"].counts == {"yes": 1.0}
    assert pairs["o2"].counts == {}  # ignorance prior, not absent


def test_bulk_put_materializes_many_cells(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.bulk_put(
        [
            ("o1", "a1", Cell(counts={"yes": 2.0}, value_space=_VALUE_SPACE)),
            ("o2", "a1", Cell(counts={"no": 3.0}, value_space=_VALUE_SPACE)),
        ]
    )
    assert store.get_cell("o1", "a1").counts == {"yes": 2.0}
    assert store.get_cell("o2", "a1").counts == {"no": 3.0}


def test_reopening_existing_file_without_schema_args_reads_persisted_schema(
    tmp_path: Path,
) -> None:
    _store(tmp_path).put_cell("o1", "a1", Cell(counts={"yes": 9.0}, value_space=_VALUE_SPACE))

    reopened = SqliteStore(tmp_path / "store.db")
    assert {o.id for o in reopened.list_objects()} == {"o1", "o2"}
    assert reopened.get_cell("o1", "a1").counts == {"yes": 9.0}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/storage/test_sqlite.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.storage.sqlite'`

- [ ] **Step 3: Implement `SqliteStore`**

```python
# kym/storage/sqlite.py
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import AttributeKind
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.model.prior import Prior
from kym.model.provenance import Provenance
from kym.storage.base import KnowledgeStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    id TEXT PRIMARY KEY,
    labels TEXT NOT NULL,
    prior_weight REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS attributes (
    id TEXT PRIMARY KEY,
    value_space TEXT NOT NULL,
    kind TEXT NOT NULL,
    precondition TEXT,
    gamma REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS priors (
    object_id TEXT PRIMARY KEY,
    weight REAL NOT NULL,
    strata TEXT
);
CREATE TABLE IF NOT EXISTS cells (
    object_id TEXT NOT NULL,
    attribute_id TEXT NOT NULL,
    counts TEXT NOT NULL,
    provenance TEXT NOT NULL,
    PRIMARY KEY (object_id, attribute_id)
);
"""


class SqliteStore(KnowledgeStore):
    """SQLite-backed KnowledgeStore. Tables are created if absent; any
    objects/attributes/priors passed in are upserted (INSERT OR REPLACE) --
    the first caller seeds the schema, every later caller just reopens the
    file with no schema args. See docs/superpowers/specs/
    2026-07-24-kyh-vinmec-symptom-kb-design.md.

    value_space is never stored per cell -- get_cell always rebinds it from
    the attribute's current row, same as InMemoryStore (architecture.md sec 2).
    """

    def __init__(
        self,
        path: str | Path,
        objects: Iterable[Object] = (),
        attributes: Iterable[Attribute] = (),
        priors: dict[str, Prior] | None = None,
    ) -> None:
        self._conn = sqlite3.connect(str(path))
        self._conn.executescript(_SCHEMA)
        for obj in objects:
            self._conn.execute(
                "INSERT OR REPLACE INTO objects (id, labels, prior_weight) VALUES (?, ?, ?)",
                (obj.id, json.dumps(obj.labels), obj.prior_weight),
            )
        for attribute in attributes:
            self._conn.execute(
                "INSERT OR REPLACE INTO attributes "
                "(id, value_space, kind, precondition, gamma) VALUES (?, ?, ?, ?, ?)",
                (
                    attribute.id,
                    json.dumps(attribute.value_space),
                    attribute.kind.value,
                    _encode_predicate(attribute.precondition),
                    attribute.gamma,
                ),
            )
        for prior in (priors or {}).values():
            self._conn.execute(
                "INSERT OR REPLACE INTO priors (object_id, weight, strata) VALUES (?, ?, ?)",
                (
                    prior.object_id,
                    prior.weight,
                    json.dumps(prior.strata) if prior.strata is not None else None,
                ),
            )
        self._conn.commit()

    def get_object(self, object_id: str) -> Object:
        row = self._conn.execute(
            "SELECT id, labels, prior_weight FROM objects WHERE id = ?", (object_id,)
        ).fetchone()
        if row is None:
            raise KeyError(object_id)
        return Object(id=row[0], labels=json.loads(row[1]), prior_weight=row[2])

    def list_objects(self) -> Iterable[Object]:
        rows = self._conn.execute("SELECT id, labels, prior_weight FROM objects").fetchall()
        return [Object(id=r[0], labels=json.loads(r[1]), prior_weight=r[2]) for r in rows]

    def get_attribute(self, attribute_id: str) -> Attribute:
        row = self._conn.execute(
            "SELECT id, value_space, kind, precondition, gamma FROM attributes WHERE id = ?",
            (attribute_id,),
        ).fetchone()
        if row is None:
            raise KeyError(attribute_id)
        return _attribute_from_row(row)

    def list_attributes(self) -> Iterable[Attribute]:
        rows = self._conn.execute(
            "SELECT id, value_space, kind, precondition, gamma FROM attributes"
        ).fetchall()
        return [_attribute_from_row(r) for r in rows]

    def get_cell(self, object_id: str, attribute_id: str) -> Cell:
        attribute = self.get_attribute(attribute_id)  # raises KeyError if unknown
        row = self._conn.execute(
            "SELECT counts, provenance FROM cells WHERE object_id = ? AND attribute_id = ?",
            (object_id, attribute_id),
        ).fetchone()
        if row is None:
            return Cell(value_space=attribute.value_space)
        counts = json.loads(row[0])
        provenance = [Provenance(**p) for p in json.loads(row[1])]
        return Cell(counts=counts, provenance=provenance, value_space=attribute.value_space)

    def put_cell(self, object_id: str, attribute_id: str, cell: Cell) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO cells (object_id, attribute_id, counts, provenance) "
            "VALUES (?, ?, ?, ?)",
            (
                object_id,
                attribute_id,
                json.dumps(cell.counts),
                json.dumps([_provenance_to_dict(p) for p in cell.provenance]),
            ),
        )
        self._conn.commit()

    def cells_for_attribute(self, attribute_id: str) -> Iterable[tuple[str, Cell]]:
        return [(o.id, self.get_cell(o.id, attribute_id)) for o in self.list_objects()]

    def get_priors(self) -> dict[str, Prior]:
        rows = self._conn.execute("SELECT object_id, weight, strata FROM priors").fetchall()
        return {
            r[0]: Prior(
                object_id=r[0], weight=r[1], strata=json.loads(r[2]) if r[2] is not None else None
            )
            for r in rows
        }

    def bulk_put(self, cells: Iterable[tuple[str, str, Cell]]) -> None:
        for object_id, attribute_id, cell in cells:
            self.put_cell(object_id, attribute_id, cell)


def _encode_predicate(predicate: Predicate | None) -> str | None:
    if predicate is None:
        return None
    return json.dumps([[attribute_id, sorted(values)] for attribute_id, values in predicate.clauses])


def _decode_predicate(raw: str | None) -> Predicate | None:
    if raw is None:
        return None
    clauses = [(attribute_id, set(values)) for attribute_id, values in json.loads(raw)]
    return Predicate(clauses=clauses)


def _attribute_from_row(row: tuple[str, str, str, str | None, float]) -> Attribute:
    id_, value_space, kind, precondition, gamma = row
    return Attribute(
        id=id_,
        value_space=json.loads(value_space),
        kind=AttributeKind(kind),
        precondition=_decode_predicate(precondition),
        gamma=gamma,
    )


def _provenance_to_dict(p: Provenance) -> dict[str, str | float | None]:
    return {"source": p.source, "value": p.value, "weight": p.weight, "obs_id": p.obs_id, "ts": p.ts}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/storage/test_sqlite.py -v`
Expected: PASS (16 tests)

- [ ] **Step 5: Lint and type check**

Run: `ruff check kym/storage/sqlite.py tests/storage/test_sqlite.py && ty check kym`
Expected: no errors. If `ruff` flags the `sqlite3`/`json` imports or line length, fix in place (this file has no per-file lint exemption, unlike `scripts/`).

- [ ] **Step 6: Commit**

```bash
git add kym/storage/sqlite.py tests/storage/test_sqlite.py
git commit -m "feat(kym): add stdlib SqliteStore implementation of KnowledgeStore"
```

---

### Task 2: `InMemoryStore` ↔ `SqliteStore` parity suite

**Files:**
- Create: `tests/storage/test_sqlite_parity.py`

**Interfaces:**
- Consumes: `kym.storage.memory.InMemoryStore`, `kym.storage.sqlite.SqliteStore` (from Task 1), `kym.model.*`.
- Produces: nothing new — this is a pure test file proving both backends behave identically, giving later work (the Vinmec pipeline plan) confidence that swapping `InMemoryStore` for `SqliteStore` anywhere is safe.

- [ ] **Step 1: Write the failing test**

```python
# tests/storage/test_sqlite_parity.py
from pathlib import Path

import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.storage.base import KnowledgeStore
from kym.storage.memory import InMemoryStore
from kym.storage.sqlite import SqliteStore

_VALUE_SPACE = ["yes", "no"]


def _objects_and_attributes() -> tuple[list[Object], list[Attribute]]:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [
        Attribute(id="a1", value_space=_VALUE_SPACE),
        Attribute(
            id="a2",
            value_space=_VALUE_SPACE,
            precondition=Predicate(clauses=[("a1", {"yes"})]),
        ),
    ]
    return objects, attributes


def _stores(tmp_path: Path) -> list[KnowledgeStore]:
    objects, attributes = _objects_and_attributes()
    memory = InMemoryStore(objects=objects, attributes=attributes)
    objects, attributes = _objects_and_attributes()  # fresh instances, no shared mutation
    sqlite = SqliteStore(tmp_path / "parity.db", objects=objects, attributes=attributes)
    return [memory, sqlite]


@pytest.mark.parametrize("store_index", [0, 1])
def test_same_operation_sequence_yields_same_results(store_index: int, tmp_path: Path) -> None:
    store = _stores(tmp_path)[store_index]

    assert {o.id for o in store.list_objects()} == {"o1", "o2"}
    assert {a.id for a in store.list_attributes()} == {"a1", "a2"}
    assert store.get_attribute("a2").precondition == Predicate(clauses=[("a1", {"yes"})])
    assert store.get_cell("o1", "a1").counts == {}
    assert store.get_cell("o1", "a1").mean("yes") == pytest.approx(0.5)

    store.put_cell("o1", "a1", Cell(counts={"yes": 3.0, "no": 1.0}, value_space=_VALUE_SPACE))
    assert store.get_cell("o1", "a1").counts == {"yes": 3.0, "no": 1.0}

    store.bulk_put([("o2", "a1", Cell(counts={"no": 2.0}, value_space=_VALUE_SPACE))])
    pairs = dict(store.cells_for_attribute("a1"))
    assert pairs["o1"].counts == {"yes": 3.0, "no": 1.0}
    assert pairs["o2"].counts == {"no": 2.0}

    with pytest.raises(KeyError):
        store.get_object("nope")
    with pytest.raises(KeyError):
        store.get_attribute("nope")
    with pytest.raises(KeyError):
        store.get_cell("o1", "nope")
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/storage/test_sqlite_parity.py -v`
Expected: FAIL if Task 1 wasn't committed yet in this environment; otherwise this should already PASS since `SqliteStore` is complete — in that case skip to Step 4. (Listed as a nominal failing step per the plan template; in practice Task 1 already makes this pass immediately.)

- [ ] **Step 3: No implementation needed**

Both backends already satisfy the shared contract from Task 1 — this task only adds the proving test.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/storage/test_sqlite_parity.py -v`
Expected: PASS (2 tests — one per `store_index`)

- [ ] **Step 5: Run the full test suite and lint**

Run: `pytest -q && ruff check kym tests && ty check kym`
Expected: all tests pass (242 pre-existing + 18 new), no lint/type errors.

- [ ] **Step 6: Commit**

```bash
git add tests/storage/test_sqlite_parity.py
git commit -m "test(kym): add InMemoryStore/SqliteStore parity suite"
```

---

## Self-Review Notes

- **Spec coverage:** the design doc's "Pre-step: `kym/storage/sqlite.py`" section is fully covered — schema (4 tables), one constructor with create-or-open semantics, preserved `KnowledgeStore` semantics (KeyError rules, ignorance-prior synthesis, `bulk_put` as raw restore), and the parity test suite it calls for.
- **Placeholder scan:** none — every step has complete, runnable code.
- **Type consistency:** `SqliteStore.__init__` signature (`path, objects=(), attributes=(), priors=None`) matches what the design doc and the parity test both call; `_attribute_from_row`/`_encode_predicate`/`_decode_predicate` are private (`_`-prefixed) and only used internally, not part of the public interface later tasks depend on.
