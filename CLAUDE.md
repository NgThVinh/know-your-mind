# CLAUDE.md

Guidance for working in this repository. Read `overview.md`, `architecture.md`, and `roadmap.md`
before making changes. This file is the operational contract; the invariants below override
convenience, cleverness, and speed.

## What this project is

`kym` ("Know Your Mind") is a reusable, domain-agnostic probabilistic guessing/recommendation
engine: objects × attributes stored as Dirichlet count cells, information-gain question
selection, soft-evidence belief updates, and additive-count learning. The inference math is a
swappable plug-in behind an `InferenceKernel` seam. A default lightweight `NaiveBayesKernel`
ships inside the core.

## Current phase: PHASE 2 (domain apps on the frozen core)

Phase 1 is complete: the core `kym/` and its default `NaiveBayesKernel` are stable, and their
public interfaces are **frozen** — changing them is a deliberate, reviewed break (`roadmap.md`).

- **`kym/` is frozen.** Build Phase 2 work in sibling packages (`kyh_triage/`, later
  `kym_kernels/…`) that depend on the core — never by modifying `kym/`. If a task seems to
  require a change inside `kym/`, stop and flag it: the seam is being drawn in the wrong place.
- **Active slice:** the Know-Your-Health triage walking skeleton (`kyh_triage/`) — a
  non-diagnostic triage app on the default kernel
  (`docs/superpowers/specs/2026-07-22-kyh-triage-walking-skeleton-design.md`).
- Deferred Phase-2 work (heavy `noisy_or` kernel, real-data ingestion, learning lock, Vietnamese
  NL agent, web front end) stays out until its own slice — see `roadmap.md`.

## Invariants — never violate these

1. **BeliefState is opaque.** Code in `engine/`, `learning/`, `debug/` must never read the
   internals of a `BeliefState`. Pass it back to the kernel; call kernel methods. If you need
   something from belief, add a method to the kernel interface — do not peek.
2. **Dependency direction is one-way:** apps → kernels → core. The core imports no domain and no
   kernel except the in-core default. `kernel/base.py` imports only from `model`.
3. **Store counts, not parameterizations.** Persistence holds raw Dirichlet counts. Kernels
   interpret counts internally on read (no shared params type on the seam; the default NB kernel
   reads `cell.mean` directly). This is what makes kernel swaps migration-free — do not break it by
   caching kernel-specific params in storage.
4. **Never hard-eliminate a candidate.** Soft evidence only; keep the floor ε so no probability
   hits exactly 0. A wrong answer must be recoverable.
5. **Prior-on-read.** `get_cell` never returns `None`; an absent cell reads back as the ignorance
   prior. Keep storage sparse; keep semantics dense.
6. **Provenance on every write.** No count is added without a `source` tag. Learning must remain
   auditable and retractable.
7. **The core is domain-agnostic.** No disease, dish, or job vocabulary in `kym/`. If a concept is
   domain-specific, it belongs in an app (Phase 2), behind a config hook if the core must be aware
   of the *shape* (e.g. the empty `LearningPolicy` lock).

## Repository layout (Phase 1)

```
kym/
  model/      object attribute cell prior provenance enums predicate
  storage/    base memory seed
  kernel/     base naive_bayes likelihood      # default kernel is in-core
  engine/     inference session gating
  learning/   learner policy ambiguity
  debug/      debugger snapshot
  config.py types.py
tests/        mirrors kym/ layout
scripts/      toy_seed.py
```

## Conventions

- **Language/stack:** Python 3.12+, fully type-annotated. `dataclass` for value types; `ABC` for
  interfaces.
- **Interfaces first.** Define/adjust signatures and docstrings (contracts) before bodies. Keep
  modules small and single-purpose.
- **Purity of the core.** No I/O, no network, no LLM calls, no printing anywhere in `kym/`
  (`debug/` returns structured data; it does not render).
- **Kernels are self-contained.** All math for a kernel lives with that kernel. The engine
  contains zero inference math.
- **Determinism.** Given the same store, kernel, and answers, a session is reproducible. No hidden
  global state; inject dependencies.
- **Naming:** `object`/`attribute`/`cell`/`belief`/`kernel` mean exactly what the architecture doc
  says. Do not overload them.

## Commands (proposed; wire up in Phase 1.0)

```
pytest                 # tests
mypy kym               # type check (must be clean)
ruff check kym tests   # lint (must be clean)
ruff format .          # format
python scripts/toy_seed.py   # end-to-end smoke run on the toy dataset
```

## How to extend (the sanctioned extension points)

- **Add a kernel:** implement `InferenceKernel` in a new module/package. Do not touch `kym/`.
  Test it in isolation, then via the engine with parity checks. A heavy kernel (deps, cost) goes
  in a separate `kym_kernels/` package (Phase 2), never in the core.
- **Add a domain:** build an app that seeds a store, chooses a kernel, and adds its own schema,
  safety, phrasing, and I/O. The core stays untouched.
- **Add a storage backend:** implement `KnowledgeStore`; preserve prior-on-read and
  counts-not-params.

If adding any of the above forces a change inside `kym/`, the seam is wrong. Fix the seam so the
core need not change — that is the whole point of the architecture.

## Definition of done (Phase 1 tasks)

A change is done when: interfaces match `architecture.md`; the six invariants hold (with a test or
assertion where feasible); `pytest`/`mypy`/`ruff` are clean; and the relevant behavioral test from
`roadmap.md` (convergence, fault tolerance, learning, gating, ambiguity, seam parity) passes.

## When in doubt

Prefer the boring, explicit option. Keep the core small and the seam thin. Do not add
speculative flexibility "for later" — the kernel seam is the *only* pre-planned flexibility the
core owes the future. Ask before widening a public interface.