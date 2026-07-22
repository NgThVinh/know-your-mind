# kym — Roadmap

Two phases, strictly ordered. **Phase 2 does not begin until Phase 1 exit criteria are met.**
The goal of Phase 1 is a *stable, reusable core* — not a product.

---

## Phase 1 — Stabilize the core (`kym` + default kernel)

Build the domain-agnostic engine and its lightweight in-core `NaiveBayesKernel`, prove it on a
small toy dataset, and lock the interfaces so downstream work can rely on them.

### Milestones

| # | Milestone | Content |
|---|---|---|
| 1.0 | Model | `Object`, `Attribute`, `Cell` (counts/mean/confidence/state), `Prior`, `Provenance`, `Predicate`, enums |
| 1.1 | Storage | `KnowledgeStore` interface + `InMemoryStore`; prior-on-read; sparse materialization; `seed_from` |
| 1.2 | Kernel seam | `InferenceKernel`, opaque `BeliefState`, `KernelResult`, `Candidate` |
| 1.3 | Default kernel | `NaiveBayesKernel` + soft `LikelihoodModel` (match/mismatch/hedge/unknown/N-A) |
| 1.4 | Engine | `Session`, `InferenceEngine` (holds a kernel), `GatingPolicy` (answer-history), the ask→answer→update→stop loop |
| 1.5 | Learning | `Learner` (additive, γ per kind, floor ε, provenance, dedup), empty `LearningPolicy` lock hook, `AmbiguityDetector` |
| 1.6 | Debug | `explain_cell` / `explain_question_choice` / `explain_result` / `snapshot` |
| 1.7 | Toy proof | `scripts/toy_seed.py` (≈5–8 objects) driving a full session end-to-end |

### Exit criteria — "stable" means all of:

- **Interfaces frozen.** `model`, `storage/base`, `kernel/base`, `engine`, `learning`, `debug`
  public signatures are settled; changing them afterwards is a deliberate, reviewed break.
- **Invariants enforced by tests/lint** (see `architecture.md` §8): belief opacity, dependency
  direction, counts-not-params, no hard-elimination, prior-on-read, provenance-always.
- **Behavioral tests pass:**
  - convergence — the toy set reaches a confident result in a sensible number of questions;
  - fault tolerance — one deliberately wrong answer still recovers the correct object;
  - learning — repeated play sharpens a target cell and its information gain rises from ≈0;
  - gating — a gated attribute is never selected before its precondition holds;
  - ambiguity — a high-count bimodal cell is flagged (not treated as unobserved);
  - seam parity — swapping in a trivial reference kernel yields consistent orchestration.
- **Type-clean and lint-clean** (mypy + ruff) with meaningful coverage on the core.
- **Docs match code** — `architecture.md` interfaces equal the shipped signatures.

Until every box above is checked, the answer to "can we start Phase 2?" is no.

---

## Phase 2 — Know Your Health (triage), full flow (IN PROGRESS)

> **Slice 1 (in progress):** Know-Your-Health triage *walking skeleton* — non-diagnostic triage
> on the default kernel over a hand-curated seed, built entirely on the frozen core. Spec:
> `docs/superpowers/specs/2026-07-22-kyh-triage-walking-skeleton-design.md`. The remaining Phase-2
> items below (heavy kernel, real-data ingestion, learning lock, NL agent, web) follow as their
> own slices.

Everything domain-specific lands here, built *on top of* the frozen core without modifying it.
Detailed design already exists in `know-your-health-triage-spec.md`; it is intentionally **not**
elaborated in this roadmap yet.

Scope (high level only — do not start until Phase 1 exits):

- **Heavy kernel** — `kym_kernels/noisy_or/` (QMR-DT): fit params from the same stored counts,
  approximate inference, differential-entropy information gain. Swapped in with **no data
  migration**.
- **Domain layer** — `kyh_triage/domain/`: disease/symptom/antecedent schema, hierarchy → gating,
  demographics → `not_applicable`.
- **Safety layer** — red-flag override (short-circuit to "seek care now"), escalation,
  non-diagnostic framing; clinical-cell learning lock via the core's `LearningPolicy` hook.
- **Data workflow** — ingestion + provenance tagging, all through `Learner.seed`. Sources map to
  engine roles: **DDXPlus** (disease–symptom *structure*, gating hierarchy, multi-value
  attributes), **HPO** common subset (frequency → Dirichlet *cells*, incl. negative "no"
  evidence), **IHME GBD 2023 VN** + WHO STEPS (Vietnam *priors*, age/sex/region strata), **MoH
  protocols (kcb.vn) + ICD-10 VN** (localized objective ground truth + disease vocabulary), and a
  **Vietnamese NER stack** (PhoBERT / VietMed-NER) to ground free-text answers. Full source→role
  mapping, caveats, and provenance tags: **`docs/kyh-data-sources.md`**.
- **Agent layer** — Vietnamese NL layer over core-as-tool: phrase, ground, converse, surface
  escalations.
- **Web** — simple HTML front end (question card, differential, red-flag banner).

### Phase 2 entry gate
Phase 1 exit criteria met **and** the kernel seam demonstrated to accept a second, heavier kernel
without any change to `kym/`.

---

## Later (not scheduled)

Additional domains reuse the frozen core unchanged: `know-your-food` (recommendation demo),
`know-your-job` (careers). Each is an app + optional kernel choice; none touches `kym`.
