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
        attribute = self.get_attribute(attribute_id)  # 1 query; raises KeyError if unknown
        cell_rows: dict[str, tuple[str, str]] = {
            r[0]: (r[1], r[2])
            for r in self._conn.execute(
                "SELECT object_id, counts, provenance FROM cells WHERE attribute_id = ?",
                (attribute_id,),
            ).fetchall()
        }
        result = []
        for obj in self.list_objects():
            if obj.id in cell_rows:
                counts_raw, prov_raw = cell_rows[obj.id]
                cell = Cell(
                    counts=json.loads(counts_raw),
                    provenance=[Provenance(**p) for p in json.loads(prov_raw)],
                    value_space=attribute.value_space,
                )
            else:
                cell = Cell(value_space=attribute.value_space)
            result.append((obj.id, cell))
        return result

    def get_priors(self) -> dict[str, Prior]:
        rows = self._conn.execute("SELECT object_id, weight, strata FROM priors").fetchall()
        return {
            r[0]: Prior(
                object_id=r[0], weight=r[1], strata=json.loads(r[2]) if r[2] is not None else None
            )
            for r in rows
        }

    def bulk_put(self, cells: Iterable[tuple[str, str, Cell]]) -> None:
        self._conn.executemany(
            "INSERT OR REPLACE INTO cells (object_id, attribute_id, counts, provenance) "
            "VALUES (?, ?, ?, ?)",
            [
                (
                    object_id,
                    attribute_id,
                    json.dumps(cell.counts),
                    json.dumps([_provenance_to_dict(p) for p in cell.provenance]),
                )
                for object_id, attribute_id, cell in cells
            ],
        )
        self._conn.commit()


def _encode_predicate(predicate: Predicate | None) -> str | None:
    if predicate is None:
        return None
    return json.dumps(
        [[attribute_id, sorted(values)] for attribute_id, values in predicate.clauses]
    )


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
    return {
        "source": p.source,
        "value": p.value,
        "weight": p.weight,
        "obs_id": p.obs_id,
        "ts": p.ts,
    }
