# kym Milestone 1.2 (Kernel Seam) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `kym/kernel/base.py` — the `InferenceKernel` ABC and its value types (`BeliefState`, `Candidate`, `KernelResult`) — the pure interface for the kernel seam, with no concrete kernel implementation.

**Architecture:** One file, `kym/kernel/base.py`, defining four things: `BeliefState(ABC)` (a no-method marker class, opaque to everything outside the owning kernel), `Candidate`/`KernelResult` (frozen dataclasses), and `InferenceKernel(ABC)` with 6 abstract methods. No `parameterize`/`KernelParams` — that was removed from the seam (see spec). The file imports only stdlib (`abc`, `dataclasses`, `typing`) — zero `kym.model` imports, since every signature uses only `str`/`float`/`set`/`dict`/`BeliefState`/`KernelResult`.

**Tech Stack:** Python ≥3.12, uv, ruff (`select=ALL`), ty, pytest — same toolchain as prior milestones.

## Global Constraints

Copied verbatim from the spec / `CLAUDE.md` — every task implicitly includes these:

- **Toolchain:** uv + ruff + ty + pytest. ruff `select = ["ALL"]`, `ignore = ["D", "COM812", "ISC001", "TC", "A003"]`, `line-length = 100`, `target-version = "py312"`. `per-file-ignores` for `tests/**/*.py`: `S101`, `PLR2004`, `INP001`. ty strict (`possibly-unresolved-reference = "error"`).
- **Layout:** `kym/kernel/` at repo root (flat, NOT `src/`). `tests/kernel/` mirrors, no `__init__.py` in `tests/`.
- **No `parameterize`/`KernelParams` on the seam.** This was removed from `architecture.md` §4 by explicit decision — do not add it back. Each future kernel parameterizes internally; the seam only defines the 6 methods below.
- **`InferenceKernel`'s exact 6 abstract methods** (verbatim signatures): `init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState`, `update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState`, `information_gain(self, attribute_id: str, belief: BeliefState) -> float`, `result(self, belief: BeliefState) -> KernelResult`, `should_stop(self, belief: BeliefState) -> tuple[bool, str]`, `advise_pruning(self, belief: BeliefState) -> set[str] | None`.
- **`BeliefState` has NO abstract methods** — it is a marker/nominal supertype, not a behavioral contract. This is intentional (not an oversight): unlike `KnowledgeStore`/`Predicate`/`InferenceKernel`, a bare concrete subclass of `BeliefState` (or `BeliefState` itself, if it had no `ABC` metaclass complications) is directly instantiable, because Python's ABC machinery only blocks instantiation when `@abstractmethod`s remain unimplemented.
- **Dependency direction (invariant 2):** `kym/kernel/base.py` imports ONLY stdlib (`abc`, `dataclasses`, `typing` for `Any`) — no `kym.model`, no `kym.storage`, no other kernel imports.
- **`KernelResult.meta` is `dict[str, Any]`**, not bare `dict` — `architecture.md`'s pseudocode shows bare `dict`, but ruff's `select=ALL` flags unparameterized generics, so the spec parameterizes it.
- **Out of scope:** `NaiveBayesKernel`, `LikelihoodModel` (Milestone 1.3 — a separate future increment), engine/learning/debug (later milestones), all of Phase 2. No domain vocabulary in `kym/`.
- **Conventions:** fully type-annotated; `ABC` for `BeliefState` and `InferenceKernel`; `dataclass(frozen=True)` for `Candidate`/`KernelResult`. No I/O / network / `print` anywhere in `kym/`.
- **Commits:** every commit message ends with a `Co-Authored-By: Claude <noreply@anthropic.com>` trailer.

---

## File Structure

| File | Responsibility |
|---|---|
| `kym/kernel/__init__.py` | Subpackage marker |
| `kym/kernel/base.py` | `BeliefState`, `Candidate`, `KernelResult`, `InferenceKernel` — the entire kernel seam contract |
| `tests/kernel/test_base.py` | Proves: `InferenceKernel` is abstract (cannot instantiate); a trivial concrete `BeliefState` subclass CAN be instantiated; `Candidate`/`KernelResult` construct and compare by value |

This is small enough (one file, four types, no cross-cutting logic) to be a single task — there is nothing here that a reviewer could approve piecemeal (e.g. approve `Candidate` while rejecting `InferenceKernel`); it is one contract, reviewed as one unit.

---

## Task 1: `InferenceKernel` ABC + value types

**Files:**
- Create: `kym/kernel/__init__.py`, `kym/kernel/base.py`, `tests/kernel/test_base.py`

**Interfaces:**
- Consumes: nothing (stdlib only — `abc`, `dataclasses`, `typing`).
- Produces: `BeliefState(ABC)` (no abstract methods), `Candidate` frozen dataclass (`object_id: str`, `score: float`), `KernelResult` frozen dataclass (`ranked: list[Candidate]`, `is_normalized: bool`, `meta: dict[str, Any]`), `InferenceKernel(ABC)` with 6 abstract methods (`init_belief`, `update`, `information_gain`, `result`, `should_stop`, `advise_pruning`). Milestone 1.3 (a future increment, not part of this plan) will implement `InferenceKernel` and subclass `BeliefState` concretely.

- [ ] **Step 1: Create `kym/kernel/__init__.py`**

```python
"""The kernel seam: InferenceKernel, opaque BeliefState, KernelResult, Candidate."""
```

- [ ] **Step 2: Write the failing tests (`tests/kernel/test_base.py`)**

```python
from dataclasses import FrozenInstanceError

import pytest

from kym.kernel.base import BeliefState, Candidate, InferenceKernel, KernelResult


def test_inference_kernel_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        InferenceKernel()  # type: ignore[abstract]


def test_belief_state_concrete_subclass_is_instantiable() -> None:
    class TrivialBelief(BeliefState):
        pass

    belief = TrivialBelief()
    assert isinstance(belief, BeliefState)


def test_candidate_construction_and_value_equality() -> None:
    a = Candidate(object_id="o1", score=0.75)
    b = Candidate(object_id="o1", score=0.75)
    assert a == b
    assert a.object_id == "o1"
    assert a.score == 0.75


def test_candidate_is_frozen() -> None:
    candidate = Candidate(object_id="o1", score=0.5)
    with pytest.raises(FrozenInstanceError):
        candidate.score = 0.9  # type: ignore[misc]


def test_kernel_result_construction_and_value_equality() -> None:
    ranked = [Candidate(object_id="o1", score=0.9), Candidate(object_id="o2", score=0.1)]
    a = KernelResult(ranked=ranked, is_normalized=True, meta={})
    b = KernelResult(ranked=ranked, is_normalized=True, meta={})
    assert a == b
    assert a.ranked == ranked
    assert a.is_normalized is True
    assert a.meta == {}
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/kernel/test_base.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kym.kernel.base'`.

- [ ] **Step 4: Implement `kym/kernel/base.py`**

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class BeliefState(ABC):
    """Opaque to the engine. Only the owning kernel interprets its contents.

    No abstract methods: this is a nominal marker supertype, not a behavioral
    contract. Each kernel defines its own concrete subclass. Deliberately
    instantiable as a bare marker (e.g. in tests) — the ABC exists for typing,
    not to force subclass structure. See architecture.md section 4.
    """


@dataclass(frozen=True)
class Candidate:
    """A single ranked candidate. Score semantics are kernel-defined."""

    object_id: str
    score: float


@dataclass(frozen=True)
class KernelResult:
    """The kernel's answer to 'what do you believe right now'."""

    ranked: list[Candidate]
    is_normalized: bool
    meta: dict[str, Any]


class InferenceKernel(ABC):
    """The kernel seam: the only methods the engine ever calls, over an
    opaque BeliefState. See architecture.md section 4.

    No parameterize()/KernelParams: turning stored counts into whatever a
    kernel's math needs is internal to each kernel and never crosses this
    seam.
    """

    @abstractmethod
    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState:
        """Construct the initial belief over `candidates` from their priors."""

    @abstractmethod
    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState:
        """Return a new belief reflecting `answer` to `attribute_id`."""

    @abstractmethod
    def information_gain(self, attribute_id: str, belief: BeliefState) -> float:
        """Expected value of asking about `attribute_id` given `belief`."""

    @abstractmethod
    def result(self, belief: BeliefState) -> KernelResult:
        """Summarize `belief` as a ranked, callable-facing result."""

    @abstractmethod
    def should_stop(self, belief: BeliefState) -> tuple[bool, str]:
        """Whether the session should stop, and why."""

    @abstractmethod
    def advise_pruning(self, belief: BeliefState) -> set[str] | None:
        """Candidate ids safe to drop from consideration, or None to prune nothing."""
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/kernel/test_base.py -v`
Expected: PASS (`5 passed`).

- [ ] **Step 6: Verify tooling is clean**

Run: `uv run ruff check kym tests && uv run ty check kym`
Expected: no errors.

- [ ] **Step 7: Run the full project suite (Milestone 1.2 exit check)**

Run: `uv run pytest`
Expected: all tests across `tests/` pass (`39` from Milestones 1.0/1.1 + `5` new kernel tests = `44 passed`).

- [ ] **Step 8: Commit**

```bash
git add kym/kernel/__init__.py kym/kernel/base.py tests/kernel/test_base.py
git commit -m "feat(kernel): add InferenceKernel ABC and BeliefState/Candidate/KernelResult"
```

(remember the `Co-Authored-By: Claude <noreply@anthropic.com>` trailer)

---

## Done criteria for this plan

- `uv run pytest` green — `44 passed` (39 model+storage + 5 kernel).
- `uv run ruff check kym tests` clean.
- `uv run ty check kym` clean.
- `kym/kernel/base.py` imports only stdlib (`abc`, `dataclasses`, `typing`) — zero `kym.model` imports (invariant 2, stricter than the doc's literal phrasing).
- `InferenceKernel` cannot be instantiated directly; `BeliefState`'s bare-subclass instantiability is proven, not merely assumed.
- No domain vocabulary, no I/O, no `parameterize`/`KernelParams` reintroduced.
