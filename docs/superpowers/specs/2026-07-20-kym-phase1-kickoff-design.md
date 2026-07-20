# Phase 1 Kickoff — Scaffold + Milestone 1.0 (Model)

**Date:** 2026-07-20
**Phase:** 1 (stabilize the core)
**Increment:** project scaffolding + Milestone 1.0 (`kym/model`)
**Status:** approved, pending implementation plan

This spec is the operational scope for the first build session. It does **not**
restate `overview.md` / `architecture.md` / `roadmap.md` — it records the
kickoff decisions and resolves the two spots the architecture doc left open.
Where this spec is silent, `architecture.md` is authoritative.

## Context

Greenfield repo: only `CLAUDE.md` + `docs/` exist, no commits, no `kym/` code.
The architecture doc is unusually complete — it pins class signatures, module
layout, and invariants. Phase 1 has 7 milestones (1.0 Model → 1.7 Toy proof).

## Kickoff decisions

1. **Toolchain:** `uv` + `ruff` + `ty` + `pytest` (per the `modern-python`
   skill, which the user invoked). Replaces the `mypy` reference in
   `CLAUDE.md`'s Commands section. That section is explicitly marked
   "proposed; wire up in Phase 1.0", so updating it is the wired-up version,
   not a contract break.
2. **Scope this session:** scaffolding + Milestone 1.0 only. Prove the
   foundation before stacking storage/kernel/engine on top.
3. **Layout:** `kym/` at repo root (not `src/kym/`), `tests/` mirroring — per
   `architecture.md` §9 and `CLAUDE.md`. This overrides the `modern-python`
   `src/`-layout default.

## Scaffolding

- `pyproject.toml`: `requires-python = ">=3.12"`, build via `uv_build`.
  Dependencies via `[dependency-groups]` (`dev`, `lint` = `ruff` + `ty`,
  `test` = `pytest`). `uv.lock` committed.
- `[project.scripts]` — follows the `python-scaffold` skill's console-entry
  convention, adapted to the `kym/`-root layout (python-scaffold uses
  `src.main:run`; we point at `kym.*`):
  ```toml
  [project.scripts]
  kym = "kym.cli:main"
  ```
  The `kym` command runs an interactive/demo session; its target
  `kym/cli.py:main` is created in **Milestone 1.7** (toy proof). Until then the
  entry is declared in `pyproject.toml` but its target is unbuilt — wiring it
  earlier is out of scope ("only add script, no more").
- `ruff`: `select = ["ALL"]`, `ignore = ["D", "COM812", "ISC001", "TC", "A003"]`
  (`A003`: `.id` entity fields shadow the builtin per `architecture.md`;
  `TC`: TYPE_CHECKING imports clash with dataclass field annotations),
  `line-length = 100`, `target-version = "py312"`.
- `ty`: strict on new code (`possibly-unresolved-reference = "error"`).
- `pytest`: minimal config; coverage gating deferred (meaningful coverage is a
  Phase 1 exit criterion, not a 1.0 one).
- `.gitignore` (Python + uv). First commit.
- **`CLAUDE.md` Commands section** updated: `mypy kym` → `ty check kym`, all
  commands prefixed with `uv run`.

## Milestone 1.0 — `kym/model/`

Value types are dataclasses; full type annotations; `ABC` for `Predicate`.

| File | Contents |
|---|---|
| `enums.py` | `AttributeKind{OBJECTIVE, EXPERIENTIAL}`, `CellState{OBSERVED, NOT_APPLICABLE, UNOBSERVED}` |
| `provenance.py` | `Provenance(source, value, weight, obs_id, ts)` — frozen dataclass |
| `prior.py` | `Prior(object_id, weight, strata)` — frozen dataclass |
| `predicate.py` | `Predicate` ABC + concrete `AnswerEquals(attribute_id, value)` |
| `object.py` | `Object(id, labels, prior_weight=1.0)` |
| `attribute.py` | `Attribute(id, value_space, kind, precondition, gamma)` |
| `cell.py` | `Cell(counts, provenance)` + `mean()` / `confidence()` / `state()` |

### `Cell` semantics

- `mean(value) = counts.get(value, 0.0) / total`; `total == 0` ⇒ `mean` returns
  `0.0` (no `None`, no division error).
- `confidence() = sum(counts.values())`.
- `state()` derives from the count vector **alone** (Cell does not know the
  prior), using module-level tunable constants:

  ```
  NOT_APPLICABLE  if mean("not_applicable") >= NA_DOMINANCE        (default 0.5)
  UNOBSERVED      if confidence()   <= MIN_CONFIDENCE_OBSERVED     (default 1.0)
  OBSERVED        otherwise
  ```

  Order matters: NA dominance is checked first. Constants live at module scope
  with a `# ponytail:` note that they are tunable and that the prior shape is
  pinned in 1.1 (prior-on-read) and 1.5 (floor ε).

### `Predicate` (the type 1.0 owes; 1.4 gating is its real consumer)

```python
class Predicate(ABC):
    def holds(self, answers: Mapping[str, str]) -> bool: ...

@dataclass(frozen=True)
class AnswerEquals(Predicate):
    attribute_id: str
    value: str
    def holds(self, answers): return answers.get(self.attribute_id) == self.value
```

No further predicate primitives — added when 1.4 gating shows a real need.

## Tests — `tests/model/` (mirror)

- `cell`: `mean` incl. missing value and empty cell; `confidence`; `state()`
  across all three branches (OBSERVED / NOT_APPLICABLE / UNOBSERVED) including
  NA-checked-first ordering.
- `provenance`: equality (frozen).
- `predicate`: `AnswerEquals.holds` true / false / missing-attribute.
- `object` / `attribute` / `prior`: construction + field defaults.
- The runnable self-check for the lazy-code rule is `tests/model/test_cell.py`
  (no `__main__` in `cell.py` — `assert`s in non-test source trip ruff `S101`
  under `select=ALL`, and the no-print invariant discourages `__main__` output).

## Out of scope this session

Storage (1.1), kernel seam (1.2), NaiveBayesKernel (1.3), engine (1.4),
learning (1.5), debug (1.6), toy proof (1.7), and **all** of Phase 2. No
domain vocabulary enters `kym/`. The six invariants (`architecture.md` §8)
apply where reachable in 1.0 — notably: model types carry no kernel/domain
coupling, and `Cell` stores counts only (no parameterization).

## Exit for this increment

`uv run pytest` green, `uv run ruff check` clean, `uv run ty check kym` clean,
and `CLAUDE.md` Commands section consistent with the installed toolchain.
