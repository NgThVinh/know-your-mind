# Know-Your-Health — Data Sources & Ingestion Strategy

**Phase 2 reference (data workflow).** Not a build doc and not a slice-1 concern — the walking
skeleton (`docs/superpowers/specs/2026-07-22-kyh-triage-walking-skeleton-design.md`) uses a small
hand-curated seed. This document is the source strategy for the *later* data-ingestion slice, and
the rationale for why each source maps where it does.

Sources are grouped by their role in the engine's cell model:

| Engine concept | Health meaning |
|---|---|
| `object` | disease / pathology |
| `attribute` | symptom or antecedent (history) |
| `cell` = counts | `P(symptom \| disease)` as Dirichlet pseudo-counts |
| `prior` | incidence / base rate |

Everything enters through `Learner.seed` as **provenance-tagged count additions** (never
parameterizations — invariant §8.3). Suggested provenance tags are listed per source below and
summarized at the end.

---

## 1. Disease–symptom structure (object × attribute) — DDXPlus (primary)

DDXPlus is close to purpose-built for this engine. It is a **synthetic** dataset released under
**CC-BY**; each "patient" carries demographics, one pathology, a set of symptoms and antecedents
(history), plus a differential diagnosis. Three properties map straight onto our design:

- It distinguishes **binary, categorical, and multi-choice** symptoms — useful for efficient
  collection. Multi-choice symptoms are **multi-valued attributes**.
- Some symptoms are organized **hierarchically**, allowing questions in a logical order. That
  symptom hierarchy **is our gating mechanism** (`Predicate` preconditions over answer history).
- It separates **symptoms from antecedents**, mirroring how clinicians weight the two differently
  when taking a history. Antecedents/demographics become **cells used for gating and as priors**.

Scale: ~**1.3 million** cases across **49 pathology groups**, averaging ~**10 symptoms** and ~**3
antecedents** per case.

**Limitations:** only 49 diseases (skewed toward common emergency / internal-medicine
presentations), and it is synthetic, derived from a commercial knowledge base — so it is correct
for the **frame/structure** but needs clinical cross-checking before it is trusted as ground truth.

**Supplementary structure sources:**

- **Binary tabular disease–symptom tables** (each row a disease, each column a symptom, cell = 0/1
  for association). Convenient for a quick bootstrap, but noisy/mixed quality — must be filtered.
- **Dialogue sets (e.g. MuZhi)** and patient–symptom corpora that mark both **explicit** and
  **implicit** symptoms. Worth studying because the explicit/implicit distinction closely mirrors
  our active-learning problem (what the user volunteers vs. what we must ask for).

Provenance: `SEED:ddxplus` (structure).

---

## 2. Frequency `P(symptom | disease)` — Human Phenotype Ontology (HPO)

HPO is the one source that gives **cells with built-in confidence** rather than plain 0/1. It
annotates each disease with phenotypic abnormalities, and annotations carry **frequency** — as
counts (e.g. `3/56`), percentages, or frequency bands. That is exactly the information a
differential-diagnosis algorithm uses to weight each sign, and it maps **directly onto our
Dirichlet pseudo-counts** (see `architecture.md` §10 for the HPO-frequency → counts recipe).

- Overall: **250,000+ annotations** across **10,000+ diseases** (rare and common), fully open.
- **Negative annotations** — a disease *not* associated with a symptom — are especially valuable:
  they are genuine **"no" evidence**, distinct from "not yet known" (`UNOBSERVED`). This is what
  lets us seed a real low `mean` for a symptom instead of the neutral ignorance prior.

**Caveat:** HPO skews heavily toward **genetic / rare** disease. Common-disease coverage is filled
by the model-inferred expansion (~**3,145 common diseases**, **132,006 annotations** from the
literature); for a Vietnamese **consumer** tool, use **only** the common-disease portion.

Provenance: `SEED:hpo`.

---

## 3. Prior — disease incidence in Vietnam (critical — do not skip)

In medicine the **base rate dominates the posterior** far more than in a food-recommendation
engine: the same symptom cluster points to **dengue first in Vietnam** and elsewhere it does not.
Priors must be Vietnam-specific.

- **IHME Global Health Data Exchange (GBD/GHDx)** has Vietnam-specific figures by **age and sex**.
  The **GBD 2023** release (published 2025-10) gives Vietnam DALY / YLL / YLD / mortality by
  age–sex–cause strata — the raw material for stratified priors.
- **Epidemiological picture** to shape priors: non-communicable diseases are ~**71%** of Vietnam's
  disease burden; **cardiovascular disease** leads premature death; in adults **stroke** and
  **depression** are leading causes; **pneumonia** is a major burden in children.
- **Risk factors** (ingested as **antecedent attributes**): WHO **STEPS** surveys in Vietnam give
  figures such as hypertension **27.3% in men / 16.2% in women** in the Mekong Delta. Note the
  same work warns against extrapolating Hanoi/HCMC data to the other ~80% of the population — so
  priors should be **region-stratified** if done rigorously (`Prior.strata` supports this).

Provenance: `SEED:gbd_vn` (priors), `SEED:steps_vn` (risk-factor antecedents).

---

## 4. Vietnamese layer (localization + grounding user input)

This is the medical version of "you-are-the-oracle" — but the oracle must be **Vietnamese
clinical sources**:

- **Ministry of Health treatment protocols** — `kcb.vn/phac-do`. Per-disease "Hướng dẫn chẩn đoán
  và điều trị", issued by Decision (e.g. **QĐ 162/QĐ-BYT 2024** on TB diagnosis, treatment, and
  prevention, among many). This is **localized, objective ground truth**, but in prose PDF form →
  an **LLM extracts it into cells** (the "knowledge-in" seam). Provenance: `SEED:moh_vn`.
- **Bilingual ICD-10 (Vietnamese)** — `icd.kcb.vn`. The standard **disease vocabulary** for the
  object space and object ids.
- **~12k Vietnamese symptom-question dataset** (GitHub) — 12,000+ Vietnamese questions about
  common-disease symptoms, built for Vietnamese medical chatbots / disease-prediction models. A
  ready **question-phrasing bank** for the NL layer.
- **Vietnamese medical NER** to ground free-text answers into a fixed value space: **VietMed-NER**
  (18 entity types, incl. symptom–disease labels), **PhoNER-COVID19** (has `SYMPTOM` & `DISEASE`
  labels), **ViMedNER**, with **PhoBERT** as the backbone. **VietMed** covers all ICD-10 disease
  groups and Vietnamese medical terminology if voice input is added later.

---

## Integration strategy (mapped to the cell model)

1. **Seed heavy objective cells** from **DDXPlus** (structure) + **HPO frequency** (confidence) →
   provenance `SEED:clinical` family (`SEED:ddxplus`, `SEED:hpo`). High `K` (seed weight) so
   gameplay learning cannot easily move clinical cells — and, in the medical domain, these sources
   are candidates for the `LearningPolicy` **clinical-cell lock**.
2. **Adjust priors to Vietnam** with **GBD/GHDx** (and STEPS for risk-factor antecedents),
   stratified by age/sex/region where feasible (`Prior.strata`).
3. **Localize** terminology and phrasing with **MoH protocols** + **ICD-10 VN**.
4. **Ground Vietnamese answers** into the fixed value space with **PhoBERT / VietMed-NER**.
5. **Gating** comes ready-made from the **DDXPlus symptom hierarchy**; **`not_applicable`** is
   derived from demographics (a pregnancy symptom → N/A for male patients).

### Provenance tag summary

| Source | Tag | Role |
|---|---|---|
| DDXPlus | `SEED:ddxplus` | disease–symptom structure, gating hierarchy, multi-value attributes |
| HPO (common subset) | `SEED:hpo` | `P(symptom\|disease)` pseudo-counts, incl. negative ("no") evidence |
| IHME GBD 2023 (VN) | `SEED:gbd_vn` | incidence priors, age/sex/region strata |
| WHO STEPS (VN) | `SEED:steps_vn` | risk-factor antecedent cells |
| MoH protocols (kcb.vn) | `SEED:moh_vn` | localized objective ground truth (LLM-extracted) |
| ICD-10 VN (icd.kcb.vn) | — (vocabulary) | disease ids / bilingual labels |

### Caveats carried forward

- **Non-diagnostic, common-disease scope.** Restrict to common conditions (per the HPO common
  subset and DDXPlus's common-disease skew); the tool surfaces possibilities and escalation, never
  a diagnosis.
- **Synthetic/commercial provenance** (DDXPlus) and **rare-disease skew** (HPO) both require the
  clinical cross-check and the common-disease filter above before a source is trusted.
- All ingestion goes through `Learner.seed` (provenance + dedup + lock), never `bulk_put`
  (`architecture.md` §10), so every clinical count stays auditable and retractable.
