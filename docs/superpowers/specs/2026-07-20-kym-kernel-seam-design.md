# Milestone 1.2 — Kernel Seam (`kym/kernel`)

**Date:** 2026-07-20
**Phase:** 1 (stabilize the core)
**Increment:** Milestone 1.2 — `InferenceKernel` ABC + `BeliefState`/`Candidate`/`KernelResult`
**Status:** approved, pending implementation plan

This spec is the operational scope for this increment. It does not restate
`overview.md` / `architecture.md` / `roadmap.md` — it records the scope
boundary and the one resolution this milestone needed. Where this spec is
silent, `architecture.md` is authoritative.

## Context

Milestone 1.1 (Storage: `KnowledgeStore` ABC + `InMemoryStore`) is complete on
`main` (commit `36dfdf0`, 39/39 tests passing). `architecture.md` §4 defines
the kernel seam — CLAUDE.md calls it "the single most important boundary in
the system." Before this increment started, the user resolved a gap in §4:
the doc previously referenced `parameterize(cell: Cell) -> KernelParams` with
`KernelParams` never defined (the same class of gap `SeedSource` had before
Milestone 1.1). The user's edit removed `parameterize` from the seam entirely
— turning stored counts into whatever a kernel's math needs is now an
*internal* per-kernel step whose output never crosses the seam. The engine
calls only six methods, none of which take or return a `kym.model` type.

## Resolution

**No `parameterize` / `KernelParams` on the seam** (per the user's edit to
`architecture.md` §4, now authoritative). Each kernel parameterizes privately
— e.g. `NaiveBayesKernel` (Milestone 1.3) will read `cell.mean(value)`
directly inside `init_belief`, needing no params type at all. This keeps
invariant §8.3 ("store counts, not parameterizations") a property of each
kernel's implementation rather than a type the seam must define. A
consequence worth recording explicitly (not a new decision, just what falls
out of the six remaining signatures): `kym/kernel/base.py` needs **zero**
imports from `kym.model` — every parameter/return type is `str`, `float`,
`set[str]`, `dict[str, float]`, `BeliefState`, or `KernelResult`. This is a
stricter result than CLAUDE.md's invariant 2 phrasing ("`kernel/base.py`
imports only from `model`") implies — trivially satisfied by importing
nothing from `model` at all.

## Scope — this increment is 1.2 only, not 1.2+1.3

`roadmap.md` lists 1.2 (kernel seam, pure interface) and 1.3 (`NaiveBayesKernel`,
the concrete default) as separate milestones — mirroring the 1.0/1.1 split.
This increment builds 1.2 alone: the ABC and its value types, no
implementation. `NaiveBayesKernel` and `LikelihoodModel` are Milestone 1.3's
job (a future brainstorm cycle), not built here.

## Scope — `kym/kernel/`

| File | Contents |
|---|---|
| `__init__.py` | Subpackage marker |
| `base.py` | `BeliefState(ABC)`, `Candidate` (frozen dataclass), `KernelResult` (frozen dataclass), `InferenceKernel(ABC)` |

```python
class BeliefState(ABC):
    """Opaque to the engine. Only the owning kernel interprets its contents.

    No abstract methods: this is a nominal marker supertype, not a behavioral
    contract. Each kernel defines its own concrete subclass (Milestone 1.3+).
    Deliberately instantiable as a bare marker if a caller ever needs a
    trivial concrete subclass with no state (e.g. tests) — the ABC here
    exists for typing, not to force subclass structure.
    """

@dataclass(frozen=True)
class Candidate:
    object_id: str
    score: float                # semantics are kernel-defined

@dataclass(frozen=True)
class KernelResult:
    ranked: list[Candidate]
    is_normalized: bool
    meta: dict[str, Any]         # bare `dict` in architecture.md's pseudocode; parameterized
                                 # here since ruff's `select=ALL` flags an unparameterized generic

class InferenceKernel(ABC):
    """The kernel seam: the only methods the engine ever calls, over an
    opaque BeliefState. See architecture.md section 4.
    """

    @abstractmethod
    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState: ...

    @abstractmethod
    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState: ...

    @abstractmethod
    def information_gain(self, attribute_id: str, belief: BeliefState) -> float: ...

    @abstractmethod
    def result(self, belief: BeliefState) -> KernelResult: ...

    @abstractmethod
    def should_stop(self, belief: BeliefState) -> tuple[bool, str]: ...

    @abstractmethod
    def advise_pruning(self, belief: BeliefState) -> set[str] | None: ...
```

Note: `BeliefState` has no abstract methods, so unlike `KnowledgeStore` or
`Predicate`, a bare `BeliefState()` (or `BeliefState` with only `pass`) is
directly instantiable — Python's ABC machinery only blocks instantiation when
unimplemented `@abstractmethod`s remain. This is intentional per the design
(a marker type), not an oversight; the test suite (below) reflects this by
testing `InferenceKernel`'s abstractness, not `BeliefState`'s.

## Invariants this milestone must hold (per `architecture.md` §8)

- **#1 (BeliefState opacity):** N/A to enforce here — `kym/kernel/base.py` is
  the *only* module allowed to know `BeliefState` might have internals; there
  is no `engine`/`learning`/`debug` code yet to violate it. Confirmed by
  scope: nothing outside `kym/kernel/` exists yet to peek.
- **#2 (dependency direction):** `kym/kernel/base.py` imports only stdlib
  (`abc`, `dataclasses`) — zero `kym.model` imports, as established above.
- **#3 (counts, not parameterizations):** satisfied by the seam's shape
  itself — no `parameterize`/`KernelParams` exists to leak a params type into
  storage or the engine.
- **#4, #5, #6:** not reachable at this layer (no candidate elimination, no
  storage, no provenance logic in a pure interface file).

## Tests — `tests/kernel/`

- `test_base.py`:
  - `InferenceKernel` cannot be instantiated directly (`TypeError`) —
    mirrors `tests/storage/test_base.py`'s pattern.
  - `Candidate` and `KernelResult` construction + value-based equality
    (frozen dataclasses).
  - A trivial concrete `BeliefState` subclass (empty body, `pass`) can be
    instantiated — proves the marker-class usage pattern works as intended,
    not that it enforces anything.

## Out of scope this increment

`NaiveBayesKernel`, `LikelihoodModel` (Milestone 1.3), engine (1.4), learning
(1.5), debug (1.6), toy proof (1.7), heavier kernels (`kym_kernels/`, Phase
2), all domain work. No domain vocabulary in `kym/`.

## Exit for this increment

`uv run pytest` green (full suite: 39 from Milestones 1.0/1.1 + new kernel
tests), `uv run ruff check kym tests` clean, `uv run ty check kym` clean.
