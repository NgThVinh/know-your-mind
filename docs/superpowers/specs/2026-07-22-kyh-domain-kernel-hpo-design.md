# KYH Phase-2: Domain Layer + Heavy Kernel + HPO — Design

**Phase 2, combined slice (three independent parts).** Bundled into one spec at the user's
request. They do **not** form a single pipeline and are intentionally decoupled:

- **Part A — Domain layer** enriches the existing DDXPlus store (antecedents + SEX + demographic
  gating). Depends on the DDXPlus ingestion already shipped.
- **Part B — Heavy kernel** (`kym_kernels/noisy_or/`) is store-agnostic: a second
  `InferenceKernel` swapped in over the *same* stored counts, proving the seam. Touches no data.
  Full design in `docs/noisy-or-kernel-spec.md` (a genuine multi-disease QMR-DT model with
  explaining-away — see Part B below for how it maps onto the seam).
- **Part C — HPO** is a new, independent data source that builds its **own** store (HPO's
  OMIM/ORPHA disease vocabulary does not overlap DDXPlus's 49 pathologies, so it cannot enrich the
  DDXPlus store — unifying object vocabularies via ICD-10 is a later slice).

Each part keeps its own module, its own tests, and its own implementation/review cycle. The only
hard invariant across all three: **`kym/` is frozen** — every part builds in sibling packages
(`kyh_triage/`, `kym_kernels/`) on the frozen core (CLAUDE.md). No part modifies `kym/`.

The `--ddxplus`-style CLI flag remains the manual-test harness: Part A extends the `--ddxplus`
path, Parts B and C each add their own flag (`--noisy-or`, `--hpo`).

---

## Part A — Domain layer: antecedents + demographic gating

### Goal
Extend DDXPlus ingestion (`kyh_triage/ddxplus.py`) with **antecedents** and **SEX**, and finally
exercise `PreconditionGating` end-to-end via **data-derived** demographic gating — the first time
the core's gating machinery is driven by real data.

### Scope decision — the DDXPlus symptom hierarchy is dropped (explicit non-goal)
DDXPlus's only hierarchical structure (`code_question` grouping, 3 groups) links a *binary* gate
(e.g. `E_53` "Do you have pain somewhere") to *categorical/multi-choice* follow-ups (`E_54`
"Characterize your pain", `E_56` "How intense…") — and categorical/multi evidences are a deferred
non-goal. Within the binary-only universe there is no binary→binary precondition to exploit. The
genuine, provable gating source is therefore **demographics**, not the symptom hierarchy. This is a
deliberate reviewed choice, recorded here so a later categorical-evidence slice can revisit the
hierarchy.

### Components (all in `kyh_triage/ddxplus.py` + tests; no `kym/` changes)

**1. Antecedents.**
- `load_evidences` keeps binary evidences **regardless of `is_antecedent`** (currently filters to
  symptoms only). Filter stays `data_type == "B"`.
- `load_conditions` reads each condition's `antecedents` dict in addition to `symptoms`; a
  condition's applicable-code set becomes `symptoms ∪ antecedents`, each intersected with the
  binary universe.
- Attribute count rises from ~96 to ~208 binary evidences. Tally/seed path is unchanged — the
  extra codes flow through the existing `_DDXPlusSeedSource` → `Learner.seed` as additive
  `SeedRecord`s. Structural-inapplicability vs true-negative semantics carry over verbatim.

**2. SEX as a scored attribute.**
- New store `Attribute(id="SEX", value_space=["M", "F"])`, `precondition=None` (always askable).
- The tally pass also counts per-condition SEX (from the CSV `SEX` column: `M`/`F`) → seeded cells
  via the same `SeedSource`, so pathologies that skew female get a real discriminative signal in
  the differential, not just a gating input.

**3. Empirical sex-gating.**
- In the same single pass over `validate.csv`, accumulate per-evidence yes-counts split by sex.
- An evidence is **sex-gated** when its `yes` count for one sex is negligible while substantial for
  the other. Threshold is a tunable module constant (`SEX_GATE_MIN`, `SEX_GATE_MAX`), e.g. gate
  when `min_sex_yes < 5` and `max_sex_yes > 200`. `# ponytail:` note names it as a heuristic knob;
  upgrade path is a proper ratio test if the dataset changes.
- Each gated attribute is constructed with `precondition=Predicate([("SEX", {"F"})])` (or `{"M"}`).
  Confirmed on 40k rows: exactly 4 F-only codes today — `E_167` (pregnancy), `E_145`
  (menstruation), `E_163` (vaginal discharge), `E_100` (hormones). All `M=0`.

### Data flow / session
The `--ddxplus` CLI path asks **SEX first** — `session = engine.apply_answer(session, "SEX", ans)`
before the belief-driven loop, mirroring the red-flag pre-screen. Thereafter the normal loop runs:
for a male, `PreconditionGating.is_eligible` returns `False` for the 4 F-only attributes
(`Predicate([("SEX", {"F"})]).evaluate({"SEX": "M"})` is `False`), so `select_question` /
`eligible_attributes` never offer them. **No probability is zeroed** — gating only declines to ask
(invariant 4: never hard-eliminate). SEX prompt text is a literal in the CLI
(`"What is your biological sex?"`), gated evidences keep their `question_en`.

### Module surface changes
- `load_evidences(path) -> dict[str, EvidenceMeta]` — filter widened (docstring updated).
- `load_conditions(path) -> dict[str, ConditionMeta]` — `ConditionMeta.code_set: frozenset[str]`
  now = symptoms ∪ antecedents (rename `symptom_codes` → `code_set`, or add `antecedent_codes` and
  union at call site — implementer's call, plan will pick one and use it consistently).
- `tally_counts(...)` — additionally returns per-condition SEX counts and the derived sex-gate map,
  or a small dataclass carrying `(cell_tallies, sex_counts, sex_gates)`. Exact shape fixed in the
  plan.
- `build_store(...)` — adds the SEX attribute, applies derived preconditions to the gated
  attributes, seeds SEX + antecedent + symptom counts.

### Testing
- **Unit** (inline fixtures, no network): antecedent parsing (a condition with both `symptoms` and
  `antecedents`); SEX tally; sex-precondition derivation (a fixture evidence that is one-sex-only →
  correct `Predicate`).
- **Integration** (real download, `pytest.skip` on network error):
  - (a) all 49 conditions still land in their own top-3 with the enriched store (regression on the
    existing proof, now with antecedents + SEX);
  - (b) **gating proof** — start a session, `apply_answer("SEX", "M")`, then assert across the whole
    session that none of the 4 F-only attribute ids are ever returned by `eligible_attributes` /
    `select_question`.

---

## Part B — Heavy kernel: noisy-OR / QMR-DT (`kym_kernels/noisy_or/`)

### Goal
Prove the kernel seam accepts a **second, heavier kernel with zero data migration** — the Phase-2
architectural centerpiece (roadmap entry gate).

### Authoritative design
The full design lives in **`docs/noisy-or-kernel-spec.md`** (committed alongside this spec) — a
complete multi-disease QMR-DT model, not a single-hypothesis simplification. It supersedes an
earlier draft of this section that assumed the engine's belief is a single normalized distribution
over candidates; that assumption is unnecessarily narrow. `KernelResult.is_normalized` (already
part of the frozen `kym/kernel/base.py` seam) exists precisely to let a kernel report **independent
per-object marginals** instead of a normalized distribution, so the full model fits the existing
seam with no core change required.

**Summary of the authoritative design** (see the linked doc for full derivations, formulas, and
the implementation-plan table in its §11):

- **Model**: diseases are independent binary switches (`P(dᵢ=on) = πᵢ`), each symptom is produced
  by noisy-OR combination of its active parent diseases plus a background leak `lⱼ`
  (`docs/noisy-or-kernel-spec.md` §1–2). This is the real QMR-DT structure, enabling genuine
  **co-morbidity** and **explaining-away** — confirming one cause of a shared symptom measurably
  lowers a competing cause's marginal, with no special-cased rule (§2.4).
- **Parameterization from stored counts** (§3): `qᵢⱼ = cell.mean("yes")` (direct estimator, exact
  under DDXPlus's one-pathology-per-case structure); leak `lⱼ` via a heuristic constant/config for
  v1; both computed privately at `init_belief` time and held in a kernel-private `NoisyORParams` —
  never written back to the store (invariant 3).
- **Inference** (§4): mean-field variational (Jaakkola–Jordan) as the v1 method — fast,
  approximate, iterates marginals `μᵢ` to convergence. Verified numerically during planning
  (toy 2-disease network) against a from-scratch reference implementation: converges, and
  reproduces explaining-away (confirming a flu-specific symptom measurably *lowers* a competing
  disease's marginal). Kernel-private math, zero engine involvement.
- **Quickscore is deferred past v1** (see the correction note at `docs/noisy-or-kernel-spec.md`
  §4.3): the doc's stated complexity direction (exponential in *absent* findings) was checked
  against brute-force-exact inference and found backwards — negative evidence is exactly
  separable per-disease in closed form with **zero** enumeration; the real combinatorial coupling
  is in *positive* findings, matching the classical QMR-DT algorithm. v1 ships variational only,
  which is the doc's own §4.2 v1 recommendation regardless of the Quickscore question. Exact
  inference (corrected) is its own follow-up slice.
- **Information gain** (§5): sum of marginal entropies as the uncertainty measure; expected
  reduction via hypothetical updates per candidate symptom.
- **Seam mapping** (§6): `init_belief` / `update` / `information_gain` / `result`
  (`is_normalized=False`, ranked by `μᵢ`) / `is_conclusive` (stable + narrow differential, not a
  single top-probability threshold) / `advise_pruning` (conservative — a low-`μ` disease can still
  rise via explaining-away, so pruning must not destroy that recovery path) / `summarize`.
- **Belief/params/config shapes**: `NoisyORBelief(BeliefState)`, `NoisyORParams`, `NoisyORConfig`
  (§7, §8, §10) — all package-private, matching this spec's "counts, not params" and "opaque
  belief" invariants.
- **Folder structure** (§9): `kym_kernels/noisy_or/{kernel,belief,params,inference,
  information_gain,config}.py` + tests. Imports only from `kym.kernel.base`, `kym.model`,
  `kym.storage` — never `kym.engine`/`kym.learning`/`kym.debug`, and never from an app.
- **Deferred to v2** (§3.4, §13): EM parameter refinement (debiases `q` when multi-disease training
  cases exist — not needed for DDXPlus's one-pathology-per-case data), multi-valued symptoms beyond
  binarization, inhibitory edges, temporal symptoms.

### Testing
Per the doc's §11 implementation-plan table and §12 "key tests" (steps 0-5, 7-8; step 6
Quickscore deferred per above): parameterization bounds, variational convergence on a toy network
with known ground truth (numbers verified during planning), the **explaining-away acid
test** (two diseases sharing a symptom; confirming one measurably lowers the other's marginal —
if this fails, the inference is wrong), information-gain non-negativity, a full-seam engine
session, and the **no-migration swap test**: same store, same seed answers, `NaiveBayesKernel` vs
`NoisyORKernel` — both produce sane ranked output, the store is provably unchanged (invariant 3).
CLI: `--noisy-or` flag for manual comparison against
`--ddxplus`.

### Non-goals (per the doc's §13 and this spec's build order)
Exact inference (Quickscore, corrected complexity direction TBD), EM parameter refinement,
multi-valued (non-binary) symptoms beyond kernel-boundary binarization, inhibitory edges,
temporal symptoms. Deferred, not abandoned.

---

## Part C — HPO frequency cells (`kyh_triage/hpo.py`)

### Goal
Ingest **Human Phenotype Ontology** disease→phenotype annotations, whose **frequency** data maps
directly onto Dirichlet pseudo-counts (cells with built-in confidence, not raw tallies), including
genuine **negative** ("no") evidence. A new `SeedSource`, seeded via `Learner.seed` — same path as
DDXPlus, different source.

### Independent store
HPO diseases are OMIM/ORPHA entities that **do not overlap** DDXPlus's 49 pathologies, so Part C
builds its **own** `InMemoryStore` (`hpo.build_store()`). Restricted to the **common-disease
subset** per `docs/kyh-data-sources.md` (HPO otherwise skews to rare/genetic disease, wrong for a
consumer triage tool). Unifying HPO ↔ DDXPlus object vocabularies via ICD-10 is a later slice.

### Data acquisition & caching
Runtime download + local cache (stdlib `urllib`, same pattern as `ddxplus.py`), no committed
fixtures:
- `phenotype.hpoa` — disease→phenotype annotations with a `Frequency` column and an `Aspect`/
  qualifier column marking `NOT` (negated) annotations.
- `hp.obo` (or `hp.json`) — the ontology, needed to resolve HPO **frequency terms** (e.g.
  `HP:0040282` "Frequent") to representative percentages.

### Frequency → counts
Each annotation's frequency is one of: a ratio `n/m` (use directly), a percentage/`x%`, or an HPO
frequency **term** mapped to its band midpoint (Obligate 100%, Very frequent ~90%, Frequent ~55%,
Occasional ~17%, Very rare ~2.5%, Excluded 0% — canonical HPO band midpoints). Convert to a
frequency `p ∈ [0,1]` and a confidence weight `K` (from the denominator when a ratio is given, else
a default), then emit two `SeedRecord`s per (disease, phenotype):
```
yes: weight = p · K
no:  weight = (1 - p) · K
```
A `NOT` (negated) annotation is genuine negative evidence → emit only the `no` record (`p = 0`).
`obs_id` per record for idempotent re-ingest (same discipline as DDXPlus).

### Module surface (`kyh_triage/hpo.py`)
- `fetch_file(name, cache_dir) -> Path`, `default_cache_dir() -> Path` (mirrors `ddxplus.py`).
- `load_frequency_terms(hp_path) -> dict[str, float]` — HPO term id → representative frequency.
- `parse_annotations(hpoa_path, common_diseases, freq_terms) -> Iterable[<annotation>]`.
- `_HPOSeedSource(SeedSource)` — yields the yes/no `SeedRecord`s; `source_tag = "SEED:hpo"`.
- `build_store(cache_dir=None) -> InMemoryStore`.

### Testing
- **Unit** (inline fixtures, no network): ratio `3/56` → correct yes/no weights; a frequency term →
  its band midpoint; a `NOT` annotation → `no`-only record.
- **Integration** (real download, `pytest.skip` on network error): `build_store()` succeeds and a
  session over a seeded common disease drives it into its own top-k.
- CLI: `--hpo` flag runs the HPO store through the engine for manual testing.

### Non-goals
Rare/genetic disease coverage, ICD-10 unification with the DDXPlus store, ontology-graph
propagation of annotations up the `is_a` hierarchy, multi-value/categorical phenotypes.

---

## Cross-cutting invariants (all three parts)
- **`kym/` frozen** — no part edits the core. (Unlike the DDXPlus slice, no `SeedSource`/
  `Learner.seed` gap remains; those now exist.)
- **Counts, not params** (invariant 3) — every source seeds raw Dirichlet counts; the noisy-OR
  kernel interprets counts internally, storing nothing kernel-specific.
- **Provenance on every write** (invariant 6) — `SEED:ddxplus` (Part A additions reuse it),
  `SEED:hpo` (Part C). Each `SeedRecord` carries an `obs_id` for idempotent re-ingest.
- **Never hard-eliminate** (invariant 4) — Part A gating declines to ask (does not zero belief);
  Part B keeps `P(f|d)` strictly inside `(0,1)` via leak + prior floor.
- **Dependency direction** (invariant 2) — apps (`kyh_triage`) → kernels (`kym_kernels`) → core
  (`kym`); the noisy-OR package imports only from `kym`, never from an app.
- All quality gates clean: `pytest`, `ruff check`, `ruff format --check`, `ty check`.

## Suggested build order
A (domain layer) → B (heavy kernel) → C (HPO). A enriches the store the others are validated
against; B is the highest-risk/highest-value architectural proof; C is purely additive. Each part
is independently shippable and reviewable.
