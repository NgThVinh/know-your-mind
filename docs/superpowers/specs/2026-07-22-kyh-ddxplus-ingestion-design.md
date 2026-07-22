# KYH DDXPlus Ingestion — Design

**Phase 2 slice.** Follows the graded-answer-scale change; proves the first real (non-curated)
data source can flow through the frozen `kym` core into a working triage session. The curated
7-condition demo (`kyh_triage/schema.py`) is untouched — this slice builds a second, independent
store and proves it via a real triage session in a test, not via the CLI.

## Goal

Ingest [DDXPlus](https://github.com/mila-iqia/ddxplus) (CC-BY, ~1.3M synthetic patient cases
across 49 pathologies) into a `kym` `InMemoryStore` using only the sanctioned ingestion path
(`Learner.update_cell`, provenance-tagged, additive counts — never `bulk_put`), and prove the
result drives a real `kyh_triage` triage session to a correct top candidate.

Scope, as decided during brainstorming:
- **All 49 pathologies** (no subset curation — DDXPlus's pathologies don't overlap the toy
  schema's 7 conditions anyway, so there's no natural subset to prefer).
- **Symptoms only** (`is_antecedent == False`) — antecedents drive DDXPlus's gating hierarchy,
  which is out of scope for this counts-only slice.
- **Binary evidences only** (`data_type == "B"`) — categorical/multi-choice evidences would need
  multi-valued attributes, explicitly out of scope ("counts only").
- **Runtime download**, not a committed fixture — the ingestion module fetches the dataset from
  its source and caches it locally; no multi-megabyte data files enter the repo.

## Data acquisition & caching

Source: the HuggingFace mirror of the CC-BY DDXPlus release,
`https://huggingface.co/datasets/aai530-group6/ddxplus` — plain, unauthenticated files:

| File | Size | Role |
|---|---|---|
| `release_evidences.json` | 120 KB | evidence metadata (binary/categorical, antecedent flag) |
| `release_conditions.json` | 21 KB | per-pathology applicable symptom/antecedent codes |
| `validate.csv` | 87 MB, ~132K rows | patient cases (all 49 pathologies) |

The **validate split** is used, not the 671 MB train split: same generative distribution per
pathology (DDXPlus samples each patient i.i.d. given its pathology), ~2,700 cases/pathology on
average — plenty for stable Dirichlet counts, far cheaper to fetch than train.

`fetch_file(name, cache_dir)` downloads via stdlib `urllib.request` into a local cache directory
(default `~/.cache/kyh_triage/ddxplus/`, overridable — tests pass a `tmp_path`-based dir) and
reuses the cached copy on subsequent calls. No new dependency (stdlib only, per CLAUDE.md's
"boring, explicit" preference).

## Parsing

- **`release_evidences.json`** — a dict keyed by evidence code (e.g. `"E_91"`) →
  `{is_antecedent, data_type, question_en, ...}`. Filtered to
  `is_antecedent is False and data_type == "B"` — this filtered set is the attribute universe.
- **`release_conditions.json`** — a dict keyed by condition name (e.g. `"Spontaneous
  pneumothorax"`) → `{symptoms: {code: {...}, ...}, antecedents: {...}, severity, icd10-id, ...}`.
  A condition's own `symptoms` keys, intersected with the binary evidence set above, are the
  evidences *applicable* to that condition.
- **`validate.csv`** — columns include `PATHOLOGY` (condition name, matches a
  `release_conditions.json` key) and `EVIDENCES` — a Python-list-literal string, e.g.
  `"['E_91', 'E_54_@_V_11']"`, parsed with `ast.literal_eval`. Binary evidence codes appear bare;
  categorical/multi-choice codes carry a `_@_value` suffix, so a bare-code membership check never
  confuses the two.

## Tally semantics — resolves the deferred absence-handling question

Only evidences in a condition's *own* `symptoms` dict are ever touched for that condition — every
other (condition, evidence) pair is never written, so its cell reads back as the ignorance prior
(prior-on-read). This is the **structural-inapplicability** case: skip, don't write a sentinel
value.

For evidences that *are* applicable to a condition, DDXPlus samples each one as an independent
per-patient draw, so a patient's absence of that evidence is a genuine negative observation, not a
missing/unasked question:

- present in a patient's `EVIDENCES` → **yes** tally
- applicable to the pathology but absent from `EVIDENCES` → **no** tally

One pass over `validate.csv` builds `{(condition, evidence): {"yes": n, "no": n}}`.

**Update (post-implementation):** while building this slice, `docs/architecture.md` section 10
turned out to specify a `SeedSource`/`Learner.seed` bulk-ingestion abstraction as the Phase 1
design — never actually built. That gap was fixed as a deliberate, reviewed break of the core
freeze (`kym/storage/seed.py`, `Learner.seed`), and `build_store` was refactored onto it. Per
populated cell, the tallies become two `SeedRecord`s (skipping zero counts), yielded by a
`_DDXPlusSeedSource(SeedSource)` and applied via a single `learner.seed(...)` call:

```python
class _DDXPlusSeedSource(SeedSource):
    def __init__(self, tallies: dict[tuple[str, str], dict[str, float]]) -> None:
        self._tallies = tallies

    @property
    def source_tag(self) -> str:
        return _SOURCE  # "SEED:ddxplus"

    def iter_records(self) -> Iterable[SeedRecord]:
        for (condition, code), counts in self._tallies.items():
            for value in ("yes", "no"):
                if counts[value] <= 0:
                    continue
                yield SeedRecord(
                    object_id=condition, attribute_id=code, value=value,
                    weight=counts[value], obs_id=f"ddxplus:{condition}:{code}:{value}",
                )

learner.seed(_DDXPlusSeedSource(tallies))
```

`Learner.seed` forwards each record to the exact same `update_cell(object_id, attribute_id, value,
weight, source, obs_id)` call this section originally specified — same counts, same provenance tag,
same `obs_id` — so every guarantee below (idempotent re-ingest, ~2,000 calls not ~1.3M) still holds
unchanged; only the entry point moved from a manual loop to the shared `SeedSource` shape that
every future source (HPO, GBD-VN) will also use.

~49 conditions × ~10-30 applicable binary symptoms each ⇒ on the order of 2,000 records total, not
one call per patient row (~1.3M). The `obs_id` makes re-running ingestion against the same store
idempotent (matches the pattern already documented in `docs/kyh-data-sources.md`).

## Module

Single file, `kyh_triage/ddxplus.py` (per earlier decision), exposing:

- `fetch_file(name: str, cache_dir: Path) -> Path`
- `load_evidences(path: Path) -> dict[str, EvidenceMeta]` (filtered to binary, non-antecedent)
- `load_conditions(path: Path) -> dict[str, ConditionMeta]`
- `tally_counts(csv_path, conditions, binary_codes) -> dict[tuple[str, str], dict[str, float]]`
- `build_store(cache_dir: Path | None = None) -> InMemoryStore`
- `_DDXPlusSeedSource(SeedSource)` — internal; turns `tally_counts`'s output into `SeedRecord`s.

`Object.id` and `Attribute.id` use DDXPlus's own strings directly (e.g. `"Spontaneous
pneumothorax"`, `"E_91"`) — ids are unconstrained strings in `kym`, so no slugging step is needed.

`build_store` constructs the `InMemoryStore` with one `Object` per condition (49) and one
`Attribute` per binary evidence that appears in *any* condition's `symptoms` dict (schema is
fixed at `InMemoryStore` construction — see `kym/storage/memory.py`), then wraps it with a
`Learner(store, LearningPolicy(), LearnerConfig())` and seeds it via `Learner.seed`
(`kym/storage/seed.py`, `kym/learning/learner.py`) instead of calling `update_cell` directly.

## Testing

- **Unit tests** (`tests/kyh_triage/test_ddxplus.py`) for `load_evidences`/`load_conditions`/
  `tally_counts` against tiny inline fixture strings (a handful of evidences, two conditions, a
  few CSV rows) — no network, fast, deterministic.
- **One integration test**, validated empirically against the real dataset before being locked in
  (see below), that calls the real `build_store()` (real download, real cache) and drives a
  session for **every** ingested condition (all 49), asserting each lands in the top-3 of its own
  differential. Wrapped in try/except around the fetch step: on any network error,
  `pytest.skip(...)` rather than failing — keeps CI green in network-restricted environments while
  still proving the real path end-to-end wherever network is available.

  **Why not `kyh_triage.triage.build_engine(store)`, and why top-3 instead of top-1:**
  `build_engine`'s constants (`CONFIDENCE_THRESHOLD=0.8`, `MAX_QUESTIONS=15`) are explicitly tuned
  and validated for the curated demo's 14-attribute schema (`kyh_triage/triage.py:19-22`). Measured
  directly against the real ingested store (96 binary attributes, 49 conditions) before writing the
  plan: reusing those constants as-is converges only 33/49 top-1 and 40/49 top-3 — the 15-question
  cap is far too tight for a space this size, not a defect in the ingestion. Removing the cap
  (`EngineConfig(max_questions=None)`, letting `should_stop`/`select_question` run out naturally)
  with truth derived from each condition's own ingested majority profile
  (`mean("yes") > mean("no")` per attribute) gives **46/49 top-1, 49/49 top-3** — a clean, universal
  result, not a sampled or cherry-picked one. The remaining top-1 misses (e.g. Pericarditis vs.
  Spontaneous pneumothorax) are genuinely hard to separate on binary symptoms alone even with full
  information — an expected consequence of this slice's symptoms-only, no-antecedents,
  no-multi-choice scope, not an ingestion bug. The test therefore builds its own uncapped
  `InferenceEngine` directly (same `NaiveBayesKernel` + `SoftLikelihood` + `PreconditionGating` the
  rest of the app uses) instead of calling `build_engine`, and asserts top-3 for all 49 conditions.

## Non-goals (deferred to later Phase-2 slices)

Antecedents, categorical/multi-choice evidences (multi-valued attributes), DDXPlus's symptom
gating hierarchy, HPO frequency-based counts, Vietnam incidence priors (GBD/STEPS), MoH
localization, and CLI wiring — `kyh_triage/cli.py`'s demo continues to use the curated schema.
