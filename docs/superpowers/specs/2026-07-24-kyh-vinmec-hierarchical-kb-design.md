# KYH Vinmec Hierarchical Knowledge Base — Design

**Phase 2 slice.** Builds a third, independent `kyh_triage` data source (alongside the curated
demo schema and the DDXPlus ingestion) from `.data/Vinmec_crawl_md/` — 80,156 Vietnamese medical
articles (781 MB), LLM-extracted into a disease × symptom knowledge base with a **hierarchical
symptom ontology** (parent/child, e.g. "Đau bụng" → "Đau bụng dưới"). Built entirely on the frozen
`kym` core; the only core-adjacent addition is a new `KnowledgeStore` backend, which is a sanctioned
extension point (`CLAUDE.md`: "Add a storage backend: implement `KnowledgeStore`"), not a change to
an existing interface.

## Goal

Turn the raw Vinmec corpus into a seeded `kym` store where:

1. Diseases are canonical `Object`s and symptoms are canonical `Attribute`s, both extracted and
   deduplicated from free-text articles by an LLM.
2. Symptoms form a **two-level hierarchy**: broad parent symptoms (no precondition) and specific
   child symptoms gated behind their parent via the existing `Predicate` mechanism.
3. The triage session naturally asks broad questions before specific ones, and specific
   child questions become eligible only once their parent is confirmed — **no changes to
   `kym/engine`, `kym/kernel`, or `kym/model`**. This is a direct extension of the
   `cough` → `cough_productive` gate already proven in `kyh_triage/schema.py`.

Scope decided during brainstorming:

- **Full corpus, LLM-triaged** — all 80,156 files are classified; only articles the triage stage
  identifies as disease/symptom education content proceed to extraction (most of the corpus is
  drug-info pages, hospital news, and hiring announcements, and is discarded at stage 1).
- **Two-level hierarchy only** (parent → child), not arbitrary-depth trees — matches the worked
  example ("Đau bụng" → "Đau bụng dưới") and keeps each `Predicate` to a single clause.
- **First LLM provider is Google Gemini**, read from `GOOGLE_API_KEY`, behind a small provider
  seam so a second provider can be added later without changing call sites.
- Persisted via a new `SqliteStore` (below) so the multi-stage, hours-long pipeline is resumable
  and the resulting store survives process exit — `InMemoryStore` alone is not viable at this
  scale.

## Pre-step: `kym/storage/sqlite.py` — `SqliteStore`

A new, stdlib-only (`sqlite3` + `json`) implementation of the existing `KnowledgeStore` ABC.
`architecture.md` §3 already anticipates this file ("A `SQLiteStore` is a later add behind the same
interface"); nothing in `kym/storage/base.py` or `memory.py` changes.

**Schema (4 tables):**

| Table | Columns | Notes |
|---|---|---|
| `objects` | `id TEXT PRIMARY KEY, labels TEXT, prior_weight REAL` | `labels` is a JSON object |
| `attributes` | `id TEXT PRIMARY KEY, value_space TEXT, kind TEXT, precondition TEXT, gamma REAL` | `value_space` JSON list; `precondition` JSON-encoded `Predicate` clauses (`set` → sorted list on write, back to `set` on read), `NULL` if none |
| `priors` | `object_id TEXT PRIMARY KEY, weight REAL, strata TEXT` | `strata` JSON object or `NULL` |
| `cells` | `object_id TEXT, attribute_id TEXT, counts TEXT, provenance TEXT, PRIMARY KEY(object_id, attribute_id)` | `counts` JSON dict; `provenance` JSON list of `{source,value,weight,obs_id,ts}` |

`value_space` is **not** stored per cell — `get_cell` rebinds it from the attribute's row at read
time, exactly like `InMemoryStore` (architecture.md §2: "value_space bound at read time"), so a
`Cell`'s shape always tracks its current attribute schema.

**Construction:** one constructor, `SqliteStore(path, objects=(), attributes=(), priors=None)`.
It runs `CREATE TABLE IF NOT EXISTS` for all four tables unconditionally, then `INSERT OR REPLACE`
any `objects`/`attributes`/`priors` passed in. The Vinmec pipeline's build stage calls it once with
the full schema; every later caller (e.g. `kyh_triage/cli.py --vinmec` on a subsequent run) calls
`SqliteStore(path)` with no schema args and reads the existing file straight away — no re-running
the pipeline to get a session.

**Preserved semantics:** `get_object`/`get_attribute` raise `KeyError` for unknown ids; `get_cell`
never raises for an absent cell (synthesizes the ignorance prior) and raises `KeyError` only for an
unknown `attribute_id`; `bulk_put` remains raw restore only. The Vinmec pipeline writes exclusively
through `Learner.seed` → `put_cell`, never `bulk_put` — same rule `ddxplus.py` already follows.

**Testing:** a parity test suite running the same operation sequence against `InMemoryStore` and
`SqliteStore` and asserting identical results (`tests/storage/test_sqlite_parity.py`).

## LLM module — `kyh_triage/llm/`

- `provider.py` — a `Protocol` (not a full ABC hierarchy, since only one implementation exists):
  `class LLMProvider(Protocol): def generate_json(self, prompt: str, schema: dict) -> dict: ...`
- `gemini.py` — `GeminiProvider`, using the `google-genai` SDK, reading `GOOGLE_API_KEY` from the
  environment (already set locally per `.env`). Includes a small retry/backoff loop (fixed small
  number of retries, exponential delay) — at 80,156-file scale, transient rate-limit/network errors
  are expected, not exceptional.

This is app-layer infrastructure (`kyh_triage/`), not core: `kym/` never gains an LLM dependency,
consistent with "no I/O, no network, no LLM calls anywhere in `kym/`" (`CLAUDE.md`).

## Pipeline — `kyh_triage/vinmec/`

Five resumable stages, each caching its output keyed by file path/hash so a crash or rate-limit
wall loses no finished work:

```
kyh_triage/vinmec/
  cache.py     # per-stage JSON cache read/write, keyed by source file path/hash
  triage.py    # stage 1
  extract.py   # stage 2
  ontology.py  # stage 3
  aggregate.py # stage 4
  build.py     # stage 5
```

**Stage 1 — triage (`triage.py`).** Cheap model (`gemini-2.5-flash-lite`). Input: article title +
first ~500 chars. Output: one of `disease_article | drug_info | irrelevant`. Only
`disease_article` proceeds.

**Stage 2 — per-article extraction (`extract.py`).** Stronger model (`gemini-2.5-flash`). For each
surviving article, extract:
- the disease(s) the article is about (raw Vietnamese name as written),
- every symptom mention, each tagged with a qualifier — one of
  `defining | common | occasional | rare` — and an optional raw parent-category hint if the text
  implies a broader category (e.g. "đau bụng dưới" naturally suggesting "đau bụng").

**Stage 3 — canonicalization (`ontology.py`).** Merges raw mentions across all articles into stable
canonical ids with parent links, producing `ontology.json`. Chosen approach: **extract-then-cluster**
— embed every raw mention (Gemini embeddings API), cluster by cosine similarity, then one batched
LLM pass per cluster assigns the canonical Vietnamese label and parent. This decouples
canonicalization cost from corpus size and gives the LLM the full set of variants at once (more
consistent than growing a registry incrementally article-by-article, which was considered and
rejected: an ever-growing in-prompt registry gets slower, costlier, and less consistent as it
scales toward the hundreds of entries expected from 80k articles).

**Stage 4 — evidence aggregation (`aggregate.py`).** For each (disease, canonical symptom) pair,
count qualifier occurrences across articles into `evidence.jsonl`, then convert to Dirichlet
pseudo-counts via a fixed table (reusing the exact convention `kyh_triage/schema.py` already uses
for its Y/N/W truth table):

```python
QUALIFIER_COUNTS = {
    "defining":   {"yes": 45.0, "no": 5.0},
    "common":     {"yes": 35.0, "no": 15.0},
    "occasional": {"yes": 25.0, "no": 25.0},
    "rare":       {"yes": 10.0, "no": 40.0},
}  # "not_mentioned" emits no record -- cell stays UNOBSERVED, per SeedSource contract
```

Multiple articles about the same (disease, symptom) pair accumulate additively through
`Learner.seed`'s normal behavior — no extra aggregation code beyond counting qualifier occurrences.

**Stage 5 — store construction (`build.py`).** One `Object` per canonical disease, one `Attribute`
per canonical symptom — child symptoms get
`precondition=Predicate(clauses=[(parent_id, {"yes", "probably_yes"})])`, top-level symptoms get
`precondition=None`. A `_VinmecSeedSource(SeedSource)` (same shape as `ddxplus.py`'s
`_DDXPlusSeedSource`) turns `evidence.jsonl` into `SeedRecord`s with `obs_id` derived from
`(disease_id, symptom_id)` for idempotent re-ingest, applied via `Learner.seed` into a `SqliteStore`
at a cache path (default `~/.cache/kyh_triage/vinmec/store.db`).

## JSON schemas

**`ontology.json`** — canonical vocabulary, hand-reviewable before it's trusted:

```json
{
  "symptoms": [
    {"id": "abdominal_pain",         "vi_label": "Đau bụng",                  "parent_id": null},
    {"id": "abdominal_pain_lower",   "vi_label": "Đau bụng dưới",             "parent_id": "abdominal_pain"},
    {"id": "abdominal_pain_upper",   "vi_label": "Đau bụng trên (thượng vị)", "parent_id": "abdominal_pain"},
    {"id": "abdominal_pain_colicky", "vi_label": "Đau quặn bụng",             "parent_id": "abdominal_pain"},
    {"id": "fever",                  "vi_label": "Sốt",                       "parent_id": null}
  ],
  "diseases": [
    {"id": "gastritis", "vi_label": "Viêm dạ dày", "aliases": ["Đau dạ dày", "Đau bao tử"], "icd10": null}
  ]
}
```

**`evidence.jsonl`** — one line per (disease, symptom) pair after aggregation, before pseudo-count
conversion (kept separate from `ontology.json` since it's fully re-derivable from the article cache,
not hand-curated):

```json
{"disease_id": "gastritis", "symptom_id": "abdominal_pain_upper", "qualifier": "defining", "article_count": 14, "source_articles": ["vie_bai-viet_dau-bao-tu-..."]}
```

## Engine integration

`kyh_triage/context.py` gains a fourth `Mode`, `"vinmec"`, that opens the `SqliteStore` at the
default cache path and builds the same `InferenceEngine` + `NaiveBayesKernel` + `SoftLikelihood` +
`PreconditionGating` every other mode uses. `kyh_triage/cli.py` gains a `--vinmec` flag alongside
the existing `--ddxplus`/`--noisy-or`, mutually exclusive with both.

No engine, kernel, or model code changes. The full session loop, unchanged:

```
loop:
    eligible = [a for a in all_attributes if gating.is_eligible(a, session.answers)]
    #   top-level symptoms (precondition=None)              -> eligible from turn 1
    #   child symptoms (precondition=Predicate([(parent_id,
    #     {"yes","probably_yes"})]))                        -> NOT eligible until parent confirmed
    #   parent answered "no"                                -> children never become eligible this session

    attr = argmax(eligible, key=lambda a: kernel.information_gain(a.id, session.belief))
    #   broad-first falls out for free: broad/parent symptoms are the ONLY eligible ones
    #   early on, and among whichever set is currently eligible, IG-argmax already picks
    #   the most discriminating one -- no hand-tuned priority score.

    answer = ask(attr)
    session = engine.apply_answer(session, attr.id, answer)
    #   if attr was a parent and answer in {"yes","probably_yes"}: its children's Predicate
    #   now evaluates True -> they enter `eligible` next iteration and compete on IG like
    #   any other question. This is the "dynamically increase priority of child symptoms"
    #   requirement, implemented entirely by existing kym/engine + kym/kernel code.
```

## Testing

- `SqliteStore` ↔ `InMemoryStore` parity tests (above).
- A hand-built 1-parent/2-children fixture (same shape as `schema.py`'s `cough`/`cough_productive`
  gate) asserting gating behavior in isolation — no LLM involved, fast, deterministic.
- Unit tests for `QUALIFIER_COUNTS` conversion and `_VinmecSeedSource.iter_records` against inline
  fixture `evidence.jsonl` rows — no network.
- A ~15-article golden set with manually-verified expected extractions, run through stages 1–2
  before the full 80k pass, to catch prompt-quality problems cheaply.
- A human-reviewable dump of the final `ontology.json` (parent/child counts, orphan-symptom rate)
  for manual review before it's wired into the production store — medical content feeding a
  non-diagnostic tool warrants a manual look, same spirit as the clinical-cell caveats already
  documented in `docs/kyh-data-sources.md`.
- One integration-style test (network-skippable, mirroring `test_ddxplus.py`'s pattern) that opens
  the resulting `SqliteStore` and drives a real triage session for a handful of well-represented
  diseases, asserting each lands in a reasonable top-k.

## Non-goals (deferred)

- Arbitrary-depth hierarchy (more than parent/child).
- A second LLM provider (the `Protocol` seam exists; only `GeminiProvider` is built).
- ICD-10 VN cross-referencing / ICD code assignment for extracted diseases.
- Vietnam-specific incidence priors (GBD/STEPS) — this slice seeds cells (`P(symptom | disease)`),
  not priors; `Prior.weight` stays at its default.
- A `LearningPolicy` clinical-cell lock for Vinmec-sourced cells (same open question already noted
  for DDXPlus/HPO in `docs/kyh-data-sources.md`).
- CLI/UX polish beyond the `--vinmec` flag (progress bars, cost estimates, etc.).
