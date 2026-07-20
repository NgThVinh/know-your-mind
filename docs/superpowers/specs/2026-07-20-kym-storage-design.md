# Milestone 1.1 — Storage (`kym/storage`)

**Date:** 2026-07-20
**Phase:** 1 (stabilize the core)
**Increment:** Milestone 1.1 — `KnowledgeStore` interface + `InMemoryStore`
**Status:** approved, pending implementation plan

This spec is the operational scope for this increment. It does not restate
`overview.md` / `architecture.md` / `roadmap.md` — it records the resolutions
this milestone needed and the scope boundary. Where this spec is silent,
`architecture.md` is authoritative.

## Context

Milestone 1.0 (the data model: `Object`, `Attribute`, `Cell`, `Prior`,
`Provenance`, `Predicate`, enums) is complete on `main` (commits `fa2498b`
through `dd1885c`, plus doc fix `52cfb01`). `architecture.md` §3 specifies
`KnowledgeStore` and `InMemoryStore`; §10 (added since the 1.0 kickoff)
specifies `SeedSource`/`SeedRecord` for bulk dataset ingestion, resolving what
was previously an undefined type reference. §10 also clarifies that dataset
ingestion is `Learner.seed`'s job (Milestone 1.5), not storage's — storage
only exposes a low-level `bulk_put` for snapshot restore.

## Resolutions

`architecture.md` §3's `KnowledgeStore` sketch has one signature that cannot
work against the `Cell` this project already built, plus a few points left
implicit. Resolved as follows (all forced by decisions already locked in
Milestone 1.0, not open design choices):

1. **`put_cell` signature.** `Cell` (as implemented) carries only `counts` and
   `provenance` — no `object_id`/`attribute_id` — so it cannot self-identify
   where to materialize. `put_cell(object_id: str, attribute_id: str, cell:
   Cell) -> None`, not the doc's bare `put_cell(cell)`.
2. **Ignorance-prior synthesis.** `get_cell` on an absent `(object_id,
   attribute_id)` returns a fresh `Cell()` (empty `counts`, empty
   `provenance`). No extra prior-shape logic needed at this layer — an empty
   `Cell` already reads as `confidence()==0.0`, `state()==UNOBSERVED` per
   Milestone 1.0's `Cell.state()`.
3. **Unknown id lookups.** `get_object(id)` / `get_attribute(id)` raise
   `KeyError` for an id not in the store's schema — standard Python idiom,
   consistent with the ABC's non-`Optional` return type (contrast with
   `get_cell`, which is documented to never raise/return `None` because
   absence there is meaningful — the ignorance prior — not an error).
4. **Schema loading.** `seed_from` is removed from `KnowledgeStore` (superseded
   by §10's `Learner.seed`). `InMemoryStore.__init__` takes `objects:
   Iterable[Object]`, `attributes: Iterable[Attribute]`, `priors:
   dict[str, Prior]` directly. Schema (objects/attributes/priors) is fixed at
   construction; only `Cell` data mutates afterward via `put_cell` /
   `bulk_put`.
5. **`cells_for_attribute` is dense at the API boundary.** It yields
   `(object_id, Cell)` for *every* object in the store's schema, synthesizing
   the ignorance prior for any object with no materialized cell for that
   attribute — "sparse storage, dense semantics" is the store's contract with
   its callers, not just `get_cell`'s.
6. **`SeedSource`/`SeedRecord` (§10) are out of scope for this milestone.**
   They belong to `Learner.seed` (Milestone 1.5); nothing in 1.1 or the 1.7
   toy proof consumes them. Building them now would ship an unused type
   (YAGNI) ahead of its only consumer.

## Scope — `kym/storage/`

| File | Contents |
|---|---|
| `base.py` | `KnowledgeStore` ABC: `get_object`, `list_objects`, `get_attribute`, `list_attributes`, `get_cell`, `put_cell`, `cells_for_attribute`, `get_priors`, `bulk_put` |
| `memory.py` | `InMemoryStore(KnowledgeStore)` — dict-backed |

```python
class KnowledgeStore(ABC):
    def get_object(self, object_id: str) -> Object: ...            # KeyError if absent
    def list_objects(self) -> Iterable[Object]: ...
    def get_attribute(self, attribute_id: str) -> Attribute: ...   # KeyError if absent
    def list_attributes(self) -> Iterable[Attribute]: ...
    def get_cell(self, object_id: str, attribute_id: str) -> Cell: ...
        # NEVER raises for absence; absent -> Cell() (ignorance prior)
    def put_cell(self, object_id: str, attribute_id: str, cell: Cell) -> None: ...
        # materializes/overwrites the cell at (object_id, attribute_id)
    def cells_for_attribute(self, attribute_id: str) -> Iterable[tuple[str, Cell]]: ...
        # (object_id, cell) for every object in the schema — dense, prior-filled
    def get_priors(self) -> dict[str, Prior]: ...
    def bulk_put(self, cells: Iterable[tuple[str, str, Cell]]) -> None: ...
        # each tuple is (object_id, attribute_id, cell) — NOT the same shape
        # as cells_for_attribute's (object_id, cell) pairs, which are already
        # scoped to one attribute_id.
        # raw restore of already-materialized cells (snapshot reload);
        # NOT the dataset-ingestion path (that's Learner.seed, Milestone 1.5)
```

`InMemoryStore`:

```python
class InMemoryStore(KnowledgeStore):
    def __init__(
        self,
        objects: Iterable[Object],
        attributes: Iterable[Attribute],
        priors: dict[str, Prior] | None = None,
    ) -> None: ...
```

Internally: `dict[str, Object]`, `dict[str, Attribute]`, `dict[str, Prior]`,
and a sparse `dict[tuple[str, str], Cell]` for materialized cells only.
`get_object`/`get_attribute` index the first two dicts (KeyError on miss).
`get_cell` looks up the sparse dict, returning `Cell()` on miss.
`cells_for_attribute` iterates `list_objects()` and calls `get_cell` for each
— reusing the same prior-synthesis path, no duplicated logic.

## Invariants this milestone must hold (per `architecture.md` §8)

- **#3 (counts, not parameterizations):** `Cell` objects pass through storage
  unmodified; the store never computes or caches a mean/parameterization.
- **#5 (prior-on-read):** `get_cell` never returns `None` and never raises for
  an absent cell; verified by test on a store with zero materialized cells.
- **#2 (dependency direction):** `kym/storage/*.py` imports only `kym.model`
  and stdlib (`abc`, `collections.abc`, `dataclasses` if needed) — no kernel,
  engine, learning, or domain imports.
- **#6 (provenance always)** is not enforceable at this layer — `put_cell`
  accepts whatever `Cell` (with whatever `provenance`) the caller built. Write
  discipline is `Learner`'s job (Milestone 1.5); storage is a dumb materializer.

## Tests — `tests/storage/`

- `test_base.py`: `KnowledgeStore` is abstract (cannot instantiate directly).
- `test_memory.py`:
  - `get_object`/`get_attribute` return the seeded value; raise `KeyError` for
    an unknown id.
  - `list_objects`/`list_attributes` return everything passed at construction.
  - `get_cell` on an absent pair returns an empty, `UNOBSERVED` `Cell()` —
    never raises.
  - `put_cell` then `get_cell` round-trips the exact `Cell` (same counts,
    same provenance).
  - `put_cell` overwrites (not merges) an existing cell at the same key.
  - `cells_for_attribute` returns one entry per object in the schema, using
    the ignorance prior for objects with no materialized cell.
  - `get_priors` returns exactly what was passed at construction; empty dict
    if `priors` was omitted.
  - `bulk_put` materializes multiple cells at once; a subsequent `get_cell`
    on each confirms the round-trip.

## Out of scope this increment

`SeedSource`/`SeedRecord` (§10 — Milestone 1.5's `Learner.seed`), kernel seam
(1.2), `NaiveBayesKernel` (1.3), engine (1.4), learning (1.5), debug (1.6),
toy proof (1.7), `SQLiteStore` (later, same interface), and all of Phase 2. No
domain vocabulary in `kym/`.

## Exit for this increment

`uv run pytest` green (full suite, model + storage), `uv run ruff check
kym tests` clean, `uv run ty check kym` clean.
