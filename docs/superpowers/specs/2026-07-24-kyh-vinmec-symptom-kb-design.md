# KYH Vinmec Symptom Knowledge Base — Design

**Phase 2 slice.** Builds a third, independent `kyh_triage` data source (alongside the curated
demo schema and the DDXPlus ingestion) from `.data/Vinmec_crawl_md/` — 80,156 Vietnamese medical
articles (781 MB), LLM-extracted into a disease × symptom knowledge base. Built entirely on the
frozen `kym` core; the only core-adjacent addition is a new `KnowledgeStore` backend, which is a
sanctioned extension point (`CLAUDE.md`: "Add a storage backend: implement `KnowledgeStore`"), not
a change to an existing interface.

## Goal

Turn the raw Vinmec corpus into a seeded `kym` store where:

1. Diseases are canonical `Object`s and symptoms are canonical `Attribute`s, both extracted and
   deduplicated from free-text articles by an LLM.
2. The extractor captures symptoms at **whatever granularity the source text expresses** — both
   general/category-level mentions ("Đau bụng") and specific/localized ones ("Đau bụng dưới") —
   but they land in the store as a **flat, sibling vocabulary**, not a parent/child tree.
3. Question order is decided **entirely by `kym`'s existing information-gain ranking** — no
   `Predicate` gating, no forced generic-before-specific ordering, **no changes to `kym/engine`,
   `kym/kernel`, or `kym/model`**.

**Why not a hierarchy (rejected during brainstorming).** The initial draft of this design gated
specific symptoms behind their general counterpart via `Predicate`, reasoning that a general
symptom "reduces more entropy" and should always be asked first. That reasoning doesn't hold:
information gain rewards *discriminative* power, not *breadth*. A symptom present across most
candidates (a broad, common one) produces a small expected belief shift when answered — most
candidates already agree on it — while a symptom concentrated in only one or two conditions can
produce a much sharper split despite being the "specific" one. Forcing generic-before-specific
would have fought the kernel's actual job, which is to ask whichever question is truly most
informative next, general or specific. Separately, unlike `cough` → `cough_productive` (a modifier
that is genuinely meaningless before the base fact — "is the cough productive" presupposes a
cough), a specific symptom like "Đau bụng dưới" is a perfectly well-formed standalone question — a
patient can answer it without ever being asked about abdominal pain in general. There is no
applicability reason to gate it either. Net effect: the extractor still captures both granularities
(that data is real and worth keeping), but nothing downstream treats one as contingent on the
other — they're independent attributes and `kym`'s existing IG-argmax orders them correctly on its
own.

Scope decided during brainstorming:

- **Full corpus, LLM-triaged** — all 80,156 files are classified; only articles the triage stage
  identifies as disease/symptom education content proceed to extraction (most of the corpus is
  drug-info pages, hospital news, and hiring announcements, and is discarded at stage 1).
- **Flat symptom vocabulary at any granularity** — general and specific symptom mentions are both
  extracted and both kept as independent canonical attributes; no parent/child structure, no
  `Predicate` gating between them.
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
- every symptom mention **at whatever granularity the text states it**, each tagged with a
  qualifier — one of `defining | common | occasional | rare`. The prompt explicitly asks for both
  general and specific mentions when the text has both (e.g. an article discussing "đau bụng"
  broadly and "đau bụng dưới" as one specific presentation yields two separate symptom mentions,
  not one collapsed into the other) — no parent/category hint is requested; each mention stands on
  its own.

**Stage 3 — canonicalization (`ontology.py`).** Merges raw mentions across all articles into a
**flat** set of canonical symptom ids, producing `ontology.json`. Chosen approach:
**extract-then-cluster** — embed every raw mention (Gemini embeddings API), cluster by cosine
similarity, then one batched LLM pass per cluster assigns the canonical Vietnamese label and
aliases. This decouples canonicalization cost from corpus size and gives the LLM the full set of
variants at once (more consistent than growing a registry incrementally article-by-article, which
was considered and rejected: an ever-growing in-prompt registry gets slower, costlier, and less
consistent as it scales toward the hundreds of entries expected from 80k articles).

Clustering here only ever **merges true synonyms/near-duplicate phrasings** of the same real-world
symptom (e.g. "đau dạ dày" and "đau bao tử" both meaning stomach pain) into one canonical id — it
must not merge a general and a specific symptom into each other (they're genuinely different
symptoms, e.g. "đau bụng" and "đau bụng dưới" stay as two distinct canonical ids). The clustering
prompt is written to preserve this distinction explicitly.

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
per canonical symptom, **all with `precondition=None`** — general and specific symptoms alike are
independent, ungated attributes; `kym`'s existing `information_gain`/`select_question` ranking
decides which gets asked first, per-session, from the actual seeded counts. A
`_VinmecSeedSource(SeedSource)` (same shape as `ddxplus.py`'s `_DDXPlusSeedSource`) turns
`evidence.jsonl` into `SeedRecord`s with `obs_id` derived from `(disease_id, symptom_id)` for
idempotent re-ingest, applied via `Learner.seed` into a `SqliteStore` at a cache path (default
`~/.cache/kyh_triage/vinmec/store.db`).

## JSON schemas

**`ontology.json`** — canonical vocabulary, hand-reviewable before it's trusted. Flat: no
`parent_id`, general and specific symptoms are plain siblings, distinguished only by their label:

```json
{
  "symptoms": [
    {"id": "abdominal_pain",         "vi_label": "Đau bụng",                  "aliases": []},
    {"id": "abdominal_pain_lower",   "vi_label": "Đau bụng dưới",             "aliases": []},
    {"id": "abdominal_pain_upper",   "vi_label": "Đau bụng trên (thượng vị)", "aliases": []},
    {"id": "abdominal_pain_colicky", "vi_label": "Đau quặn bụng",             "aliases": []},
    {"id": "fever",                  "vi_label": "Sốt",                       "aliases": []}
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
    #   every Vinmec symptom has precondition=None -> all are eligible from turn 1,
    #   general and specific alike. No structural ordering is imposed.

    attr = argmax(eligible, key=lambda a: kernel.information_gain(a.id, session.belief))
    #   whichever symptom best splits the CURRENT belief wins, regardless of whether it
    #   reads as "general" or "specific" in Vietnamese. Early on, when the candidate set
    #   is still broad, a common category-level symptom often does win, simply because it
    #   happens to separate large clusters of candidates well -- but that's an emergent
    #   property of the seeded data, not a rule the engine enforces. A sharply diagnostic
    #   specific symptom is free to outrank it, and should.

    answer = ask(attr)
    session = engine.apply_answer(session, attr.id, answer)
    #   belief updates from cell.mean(attr.id, answer) exactly as for any other attribute;
    #   no eligibility side-effects since nothing is gated on this answer.
```

## Testing

- `SqliteStore` ↔ `InMemoryStore` parity tests (above).
- A hand-built fixture with one broad, low-discriminative symptom (near-uniform `yes` across most
  candidates) and one narrow, high-discriminative symptom (concentrated in a single candidate),
  asserting that `kernel.information_gain` ranks the **narrow** one higher — a regression test that
  locks in the design's core premise (IG rewards discriminative power, not breadth) so it can't
  silently regress into "always ask the general one first" behavior. No LLM involved.
- Unit tests for `QUALIFIER_COUNTS` conversion and `_VinmecSeedSource.iter_records` against inline
  fixture `evidence.jsonl` rows — no network.
- A ~15-article golden set with manually-verified expected extractions, run through stages 1–2
  before the full 80k pass, to catch prompt-quality problems cheaply — including at least one
  article that mentions both a general and a specific symptom, to confirm stage 2 extracts both
  as separate mentions and stage 3 keeps them as separate canonical ids.
- A human-reviewable dump of the final `ontology.json` (duplicate/alias merges, symptom count) for
  manual review before it's wired into the production store — medical content feeding a
  non-diagnostic tool warrants a manual look, same spirit as the clinical-cell caveats already
  documented in `docs/kyh-data-sources.md`.
- One integration-style test (network-skippable, mirroring `test_ddxplus.py`'s pattern) that opens
  the resulting `SqliteStore` and drives a real triage session for a handful of well-represented
  diseases, asserting each lands in a reasonable top-k.

## Non-goals (deferred)

- Any parent/child or `Predicate`-gated symptom structure (considered and rejected — see Goal).
- A second LLM provider (the `Protocol` seam exists; only `GeminiProvider` is built).
- ICD-10 VN cross-referencing / ICD code assignment for extracted diseases.
- Vietnam-specific incidence priors (GBD/STEPS) — this slice seeds cells (`P(symptom | disease)`),
  not priors; `Prior.weight` stays at its default.
- A `LearningPolicy` clinical-cell lock for Vinmec-sourced cells (same open question already noted
  for DDXPlus/HPO in `docs/kyh-data-sources.md`).
- CLI/UX polish beyond the `--vinmec` flag (progress bars, cost estimates, etc.).
