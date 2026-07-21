# Milestone 1.3 — Default Kernel (`NaiveBayesKernel`)

**Date:** 2026-07-20
**Phase:** 1 (stabilize the core)
**Increment:** Milestone 1.3 — `NaiveBayesKernel` + `LikelihoodModel`/`SoftLikelihood`, plus
required amendments to Milestone 1.2's `InferenceKernel` ABC and to Milestones 1.0/1.1's
`Cell`/`KnowledgeStore` (Dirichlet-smoothed `mean`, fixing a hard-elimination leak)
**Status:** approved, pending implementation plan

This spec is the operational scope for this increment. It does not restate
`overview.md` / `architecture.md` / `roadmap.md` — it records the resolutions
this milestone needed and the scope boundary. Where this spec is silent,
`architecture.md` is authoritative (as of this spec's writing — see
"Doc reconciliation" below for the one place this spec's approval changed it).

## Context

Milestone 1.2 (Kernel Seam: `InferenceKernel` ABC + `BeliefState`/`Candidate`/
`KernelResult`) is complete on `main` (commit `f41de97`, 44/44 tests passing).
Since then, the user edited `architecture.md` substantially: §4's
`InferenceKernel` gained `is_conclusive` (renamed from `should_stop`) and a
new `summarize` method; §4.1 pinned the exact `information_gain` formula and
its alphabet (attribute `value_space`, not the response scale — with a
rigorous justification for why); §5/§8 threaded the stop-ownership split
(kernel judges belief via `is_conclusive`, engine judges exhaustion) through
consistently; §11 added `LikelihoodModel`/`SoftLikelihood`,
`NaiveBayesConfig`, and the other previously-undefined types referenced
elsewhere in the doc, explicitly to "complete the 1.2 freeze."

## Scope — this increment has three parts

Design review surfaced a real invariant-4 leak in the original Part
B/resolution-5 plan (below, kept for its historical record but superseded):
`Cell()` — the ignorance prior `get_cell` returns for an unmaterialized cell
— has empty `counts`, so `cell.mean(v) == 0.0` for every `v`. Fed into
`update`'s `Σ_v mean(o,v)·likelihood(v,answer)`, an object with *any* fully
unobserved cell for the asked attribute gets `evidence == 0` and is
hard-eliminated the moment that attribute is asked — on ordinary, expected
data (a sparse cell), not just a malformed `priors` dict. The user's fix
(now in `architecture.md` §2/§3/§4.1/§6/§8) moves the positivity guarantee
into `Cell.mean` itself via Dirichlet (Laplace) smoothing:
`mean(v) = (counts.get(v,0) + α) / (N + α·|value_space|)`, `α = PRIOR_ALPHA
> 0`. This makes `mean` a proper, everywhere-positive distribution for
*every* cell, observed or not — `N=0` gives uniform `1/|V|` ("could be
anything"), never `0` ("impossible"). This reopens **shipped, reviewed code
in Milestones 1.0 and 1.1** (`Cell`, `KnowledgeStore.get_cell`), because
`mean` now needs `value_space` to know the smoothing denominator, and only
the store (which knows the attribute) can bind it for the synthesized
ignorance cell.

**Part 0 — rework `Cell` and `get_cell` for Dirichlet-smoothed `mean`
(reopens Milestones 1.0/1.1).**
- `kym/model/cell.py`: add a required `value_space: list[str]` field; change
  `mean(value)` to the smoothed formula above when `value in self.value_space`,
  else `0.0` (structurally impossible — zero mass, not smoothed, since
  Dirichlet mass only exists over `value_space`). `confidence()`/`state()`
  are unchanged in logic (confidence still counts only observed mass, `N`,
  excluding `α` — see resolution 8).
- `kym/config.py` (**new file**, scoped to what 1.3 actually consumes —
  `EngineConfig`/`LearnerConfig` are later milestones' additions to this same
  file, not built now): `PRIOR_ALPHA: float = 1.0`.
- `kym/storage/memory.py`: `get_cell` binds `value_space` from the resolved
  `Attribute` when synthesizing the ignorance cell (materialized cells
  already carry their own `value_space` from whenever they were written —
  no rebinding needed on that path).
- `kym/storage/base.py`: docstring update — `get_cell` now also raises
  `KeyError` if `attribute_id` is unknown (see resolution 10).
- All existing `Cell(...)` construction sites in `tests/model/test_cell.py`
  and `tests/storage/test_memory.py` are rewritten for the new required
  field and the new `mean` semantics.

**Part A — amend `kym/kernel/base.py` (Milestone 1.2's shipped code) to match
the current spec.** The ABC as built no longer matches `architecture.md` §4:
it still has `should_stop` (not `is_conclusive`) and lacks `summarize`. This
amendment is a prerequisite for Part B, not scope creep — `NaiveBayesKernel`
must implement the ABC as it currently stands to be instantiable at all.

**Part B — implement the default kernel:** `kym/kernel/likelihood.py`
(`LikelihoodModel` ABC + `SoftLikelihood`) and `kym/kernel/naive_bayes.py`
(`NaiveBayesBelief` + `NaiveBayesKernel`), per `architecture.md` §4.1 and
§11, with `NaiveBayesConfig` added to `kym/config.py` (alongside
`PRIOR_ALPHA` from Part 0).

## Resolutions

Several points in `architecture.md` were approximate, silent, or structurally
underspecified for this milestone. All resolved during design review (a
mix of the user's direct edits to `architecture.md` and points settled in
this conversation):

1. **`init_belief` never starts a candidate at zero belief (invariant §8.4)
   — a mechanism distinct from, and still needed alongside, Part 0's
   `Cell.mean` smoothing.** The posterior update is multiplicative:
   `posterior(o) ∝ belief(o) · evidence(o)`. Part 0's `α` smoothing keeps
   `evidence(o)` (derived from `mean(o,v)`) positive for every cell,
   observed or not — but `belief(o)` itself is set once, in `init_belief`,
   *before* any cell is read, directly from the `priors` dict. If a
   candidate is missing from `priors` — the **normal** case for an object
   with no `Prior` override, since `KnowledgeStore.get_priors()` is
   documented sparse (§3) — or has a `0.0`/negative value, `belief(o) = 0`
   and no amount of positive `evidence` in later `update` calls can recover
   it (`0 · anything = 0`, forever). These are two independent
   multiplication factors in the same formula; smoothing one does not
   rescue the other. Resolved: `init_belief` computes
   `effective_prior(o) = max(priors.get(o, 0.0), config.prior_floor)` for
   every `o` in `candidates` before normalizing — exactly as originally
   specified. `NaiveBayesConfig.prior_floor: float = 1e-6` (kernel-owned,
   distinct from the model-wide `PRIOR_ALPHA` — one guards initial belief,
   the other guards per-cell evidence).

2. **`SoftLikelihood.likelihood(stored_value, answer)` dispatches on the
   answer token alone, not on attribute context** — the frozen signature
   carries no `Attribute`/`value_space`/`kind`. Resolved dispatch (a single
   rule set that correctly covers both the binary and categorical cases):
   - `answer == "unknown"` → `1.0`, regardless of `stored_value`.
   - `answer in {"probably_yes", "probably_no"}` → hedge logic relative to
     `stored_value`: exact values are given in the truth table below (item 3)
     — that table, not this prose, is the authoritative source for
     implementation. In summary: a hedge scores `0.65` when it leans toward
     `stored_value`'s polarity, `0.35` when it leans away, and `0.15` when
     `stored_value == "not_applicable"` (no polarity to lean toward).
   - Otherwise (definite binary values, or any categorical value) → plain
     equality: `0.85` if `answer == stored_value`, else `0.15`.
   - **Documented constraint:** `"probably_yes"`, `"probably_no"`, and
     `"unknown"` are reserved response-scale tokens and must never appear in
     any `Attribute.value_space`. This is what makes the token-only dispatch
     correct — a categorical attribute using `"yes"` as one of its category
     labels is fine (falls through to plain equality), but a category
     literally named `"probably_yes"` would mis-dispatch. `Attribute`'s
     model-layer validation is unchanged (Milestone 1.0 is frozen); this is
     a documented usage contract, not a new runtime check.

3. **Complete binary truth table** (15 cells: 3 possible `stored_value`s —
   `yes`/`no`/`not_applicable` — × 5 answer tokens):

   | stored_value \ answer | yes | probably_yes | unknown | probably_no | no |
   |---|---|---|---|---|---|
   | `yes` | 0.85 | 0.65 | 1.0 | 0.35 | 0.15 |
   | `no` | 0.15 | 0.35 | 1.0 | 0.65 | 0.85 |
   | `not_applicable` | 0.15 | 0.15 | 1.0 | 0.15 | 0.15 |

   Categorical: `answer == stored_value → 0.85`, `answer == "unknown" → 1.0`,
   otherwise `→ 0.15`.

4. **`advise_pruning` is non-mutating and never drops a candidate from the
   underlying belief.** `NaiveBayesBelief` retains every candidate it was
   constructed with for the lifetime of the session — its internal dict
   never loses a key. `advise_pruning`'s returned `set[str]` is advisory
   (which ids are safe to stop asking about); `update` and
   `information_gain` still operate over every candidate the belief holds,
   because no `InferenceKernel` method takes a "live set" parameter. This is
   correct and sufficient for NB (cheap to update all candidates every
   turn); it is explicitly a Phase-2-relevant limitation for expensive
   kernels, noted with a code comment, not solved here.

5. **Invariant #4 (never hard-eliminate) holds by construction, via two
   independent positive-factor guarantees — not one.** `prior_floor`
   (resolution 1) keeps every *initial* belief `> 0`. `Cell.mean`'s `α`
   smoothing (Part 0) keeps `mean(o,v) > 0` for every value in every cell,
   observed or not — and `SoftLikelihood`'s range is `[0.15, 1.0]`, never
   `0` — so `evidence(o) = Σ_v mean(o,v)·likelihood(v,answer)` is a sum of
   positive terms, always `> 0`. The update rule
   `posterior(o) ∝ belief(o) · evidence(o)` is therefore a product of two
   independently-guaranteed-positive quantities for every `o`, for every
   answer, forever. Both guarantees are load-bearing; dropping either one
   reopens hard-elimination from a different direction (a missing prior, or
   an unmaterialized cell, respectively). This becomes a test (see Tests,
   below), not an added code path beyond what's already specified.

6. **`is_conclusive`'s reason string:** `(True, "confident")` when
   `top_belief > config.confidence_threshold`; `(False, "")` otherwise. The
   tuple's second element is part of the frozen per-kernel contract, so it
   needs a pinned value, not just a truthy/falsy first element.

7. **`update` returns a new `NaiveBayesBelief`; never mutates `self` or the
   passed-in belief.** Required by CLAUDE.md's determinism rule (no hidden
   in-place state) and by the engine's usage pattern
   (`s.belief = kernel.update(...)`, per `architecture.md` §5).

8. **`Cell.confidence()` is unchanged: observed mass `N` only, excluding
   `α`.** Per `architecture.md` §2 ("confidence measures evidence, and the
   uniform prior is not evidence"), `α` never enters `confidence()` or
   `state()`'s thresholds — an unobserved cell still has `confidence() ==
   0.0` and `state() == UNOBSERVED`, exactly as before Part 0. Only `mean`
   changes.

9. **`Cell.mean(value)` for a `value` structurally outside `value_space`
   returns `0.0`, not smoothed.** Smoothing only applies to values within
   the attribute's own `value_space` (Dirichlet mass is only defined over
   the space it partitions). This is what lets `Cell.state()`'s existing
   `mean("not_applicable")` NA-dominance check keep working unmodified for
   attributes whose `value_space` doesn't include `"not_applicable"` at all
   (per the modeling guideline in `architecture.md` §2: a pure binary
   attribute should be `{yes, no}`, not padded with an inapplicable N/A
   slot) — no special-casing needed in `state()`.

10. **`Cell` stays a plain (mutable) dataclass; `get_cell` raises `KeyError`
    for an unknown `attribute_id`.** `Cell` gains the required
    `value_space: list[str]` field but is not frozen — no change to its
    mutability model (Milestone 1.1 already established `put_cell`/`get_cell`
    alias the same `Cell` object by reference). Binding `value_space` for
    the synthesized ignorance cell requires `get_cell` to resolve
    `attribute_id` to an `Attribute` internally; if `attribute_id` isn't in
    the store's schema, `get_cell` raises `KeyError` — consistent with
    `get_object`/`get_attribute`'s existing contract for an unknown *schema*
    id. This does not weaken `get_cell`'s "never raises" guarantee, which is
    specifically about *cell* absence (no materialized entry for a valid
    `(object_id, attribute_id)` pair), not an invalid `attribute_id`.

## Doc reconciliation (fixed as part of this spec's approval)

`architecture.md` §4.1's and §11's constructor pseudocode omitted `store`
(`NaiveBayesKernel(likelihood, config)`), even though every method that reads
`mean(o,v)` needs a `KnowledgeStore` and no `InferenceKernel` method
signature carries one. This was judged a small, already-agreed correction
(not a new design decision) and fixed directly in `architecture.md` alongside
adding `prior_floor` to `NaiveBayesConfig`. Current, correct signature:

```python
NaiveBayesKernel(store: KnowledgeStore, likelihood: LikelihoodModel, config: NaiveBayesConfig)
```

## Scope — files

| File | Contents |
|---|---|
| `kym/model/cell.py` | **Modified** (Part 0): add required `value_space: list[str]` field; `mean(value)` uses Dirichlet smoothing `(counts.get(v,0)+α)/(N+α·|value_space|)` for `value in value_space`, else `0.0`. `confidence()`/`state()` unchanged (resolution 8/9). Stays a plain (mutable) dataclass (resolution 10). |
| `kym/config.py` | **New file** (Part 0 + Part B combined — this is the first file to touch `kym/config.py`, so both additions land in the same file/task): `PRIOR_ALPHA: float = 1.0` (Part 0); `NaiveBayesConfig` frozen dataclass with `confidence_threshold`, `prune_floor`, `prior_floor` (Part B) |
| `kym/storage/memory.py` | **Modified** (Part 0): `get_cell` resolves `attribute_id` → `Attribute` (raises `KeyError` if unknown, resolution 10) and binds `value_space` onto the synthesized ignorance `Cell()` |
| `kym/storage/base.py` | **Modified** (Part 0): docstring update on `get_cell` noting the `KeyError`-on-unknown-`attribute_id` case |
| `tests/model/test_cell.py` | **Modified** (Part 0): every `Cell(...)` call gets a `value_space`; `mean` tests rewritten for smoothed values; add smoothing-specific cases (uniform on empty, vanishing smoothing as `N` grows, out-of-`value_space` still `0.0`) |
| `tests/storage/test_memory.py` | **Modified** (Part 0): every `Cell(...)` call gets a `value_space`; add a case proving `get_cell`'s synthesized ignorance cell carries the correct `value_space` from the attribute; add the new `KeyError`-on-unknown-`attribute_id` case |
| `kym/kernel/base.py` | **Modified** (Part A): `should_stop` → `is_conclusive` (rename only, same signature); add abstract `summarize(self, belief: BeliefState) -> dict[str, Any]` |
| `tests/kernel/test_kernel_base.py` | **Modified** (Part A): no existing test needs changes (none reference `should_stop` by name — the rename is internal to `base.py`); add one new test that a stub subclass omitting only `summarize` is uninstantiable (locks the new method's enforcement, since the file's existing abstractness test doesn't verify any specific method) |
| `kym/kernel/likelihood.py` | **New** (Part B): `LikelihoodModel(ABC)`, `SoftLikelihood(LikelihoodModel)` |
| `kym/kernel/naive_bayes.py` | **New** (Part B): `NaiveBayesBelief(BeliefState)`, `NaiveBayesKernel(InferenceKernel)` |
| `tests/kernel/test_likelihood.py` | **New**: full 15-cell binary truth table + categorical cases |
| `tests/kernel/test_naive_bayes.py` | **New**: see Tests section |

## Tests

**`test_cell.py` (Part 0, modified/extended):**
- Existing tests rewritten with an explicit `value_space` per `Cell(...)`
  call; assertions updated for smoothed values (e.g. `Cell({"a": 3.0},
  value_space=["a","b"]).mean("a")` is no longer exactly `0.75` — it's
  `(3+1)/(4+2) ≈ 0.667` with default `α=1.0`; tests must use the smoothed
  expected value, not the old raw ratio).
- **Uniform on empty:** `Cell(value_space=["yes","no","not_applicable"]).mean("yes")
  == 1/3` for every value (not `0.0`).
- **Vanishing smoothing:** a heavily-seeded cell (`{"yes": 47, "no": 3}`,
  `value_space=["yes","no","not_applicable"]`) has `mean("yes") ≈ 0.906`
  (matches `architecture.md`'s own worked example, `48/53`).
- **Out-of-`value_space` is `0.0`, not smoothed** (resolution 9): a cell with
  `value_space=["yes","no"]` (no `not_applicable`) has
  `mean("not_applicable") == 0.0` exactly — proves `Cell.state()`'s existing
  NA-dominance check is unaffected for attributes that don't include N/A.
- `confidence()`/`state()` behavior is unchanged from the pre-Part-0 tests
  (resolution 8) — same assertions, just with `value_space` added to each
  `Cell(...)` call.

**`test_memory.py` (Part 0, modified/extended):**
- Existing `Cell(...)` calls updated with `value_space`.
- **New:** `get_cell` on an unmaterialized `(object_id, attribute_id)`
  returns a `Cell` whose `value_space` matches the registered `Attribute`'s
  `value_space` exactly (proves the store-side binding, not just that some
  default was used).
- **New:** `get_cell` with an `attribute_id` not in the store's schema
  raises `KeyError` (resolution 10) — mirrors the existing
  `get_attribute`-unknown-id test's pattern.

**`test_kernel_base.py` (Part A, modified):**
- No existing test references `should_stop`/`is_conclusive` by name (the 5
  tests cover `InferenceKernel`'s abstractness, `BeliefState` subclassing,
  and `Candidate`/`KernelResult` construction/equality — none call a
  specific abstract method). The rename is entirely internal to
  `kym/kernel/base.py`; the 5 existing tests need no changes.
- New: a stub `InferenceKernel` subclass implementing every abstract method
  except `summarize` is uninstantiable (`TypeError`) — locks `summarize`'s
  enforcement specifically, since the pre-existing abstractness test only
  proves *some* method is abstract, not this one.

**`test_likelihood.py` (Part B, new):**
- All 15 binary cells from the truth table (resolution 3), parametrized.
- Categorical: match, mismatch, unknown.
- `not_applicable` under `probably_yes`/`probably_no` (the two cells the
  design review specifically flagged as missing from the doc) — both 0.15.

**`test_naive_bayes.py` (Part B, new):**
- `init_belief`: normalizes a complete positive-priors dict correctly.
- `init_belief` **zero/missing/negative-prior recovery** (resolution 1): a
  candidate absent from `priors`, or given `0.0` or a negative value, still
  starts with belief `≥ config.prior_floor` (normalized), not `0`.
- `update`: posterior math on a small hand-computed 2-object example (verify
  the exact renormalized numbers, not just relative ordering).
- `update` returns a **new** `NaiveBayesBelief` object; the input belief
  passed to `update` is unchanged after the call (resolution 7).
- **Invariant #4 guard** (resolution 5): after any single `update` call, no
  candidate's belief is exactly `0.0`; after a "wrong then corrected"
  two-answer sequence (a candidate's belief driven low, then an answer that
  favors it), that candidate's belief strictly increases — recovery is
  possible, not just non-zero.
- **IG ordering** with **two attributes** (not one — a single attribute only
  tests the scalar, not ordering): one attribute whose values split the
  candidate set roughly evenly (higher IG) and one that doesn't discriminate
  between them at all (IG ≈ 0) — assert the splitting attribute's IG is
  strictly greater.
- **IG-alphabet invariance** (locks resolution/§4.1's IG-alphabet decision):
  changing `SoftLikelihood`'s hedge constants (e.g. constructing a second
  `SoftLikelihood`-like instance with different hedge values, or directly
  computing IG with a stubbed likelihood) does not change `information_gain`'s
  result, since IG marginalizes over `value_space` via `mean(o,v)` — never
  through `likelihood`.
- **`"unknown"` answer is a no-op on belief:** `update(belief, attr, "unknown")`
  produces a posterior equal (within floating-point tolerance) to the prior
  belief — provable since `Σ_v mean(o,v)·1.0 = 1` for every candidate.
- `is_conclusive`: `(True, "confident")` above threshold, `(False, "")` at or
  below.
- `advise_pruning`: returns objects at/above `prune_floor · max(belief)`;
  never returns `None` for NB (always keeps at least the max); confirm the
  underlying belief's candidate set is unchanged after the call (resolution 4
  — non-mutating).
- `summarize`: shape is `{"ranked": [(object_id, prob), ...], "top": (object_id, prob)}`.
- `result`: `KernelResult(ranked=..., is_normalized=True, meta={})`, sorted
  descending by score.

## Invariants this milestone must hold (per `architecture.md` §8)

- **#1 (BeliefState opacity):** `NaiveBayesBelief`'s internals (a
  `dict[str, float]`) are read only by `NaiveBayesKernel` itself — nothing
  outside `kym/kernel/naive_bayes.py` inspects it (no engine/debug exists
  yet to violate this, but the type itself doesn't leak).
- **#2 (dependency direction):** `kym/model/cell.py` gains its first
  cross-module import — `from kym.config import PRIOR_ALPHA` — for the
  smoothing constant (Part 0). This is a new edge (`model` depending on the
  shared `kym/config.py`, which architecture.md places outside `model` in
  the folder structure) but stays within the core, not a kernel or domain;
  `kym/config.py` itself imports nothing from `kym`. `kym/kernel/likelihood.py`
  imports only stdlib. `kym/kernel/naive_bayes.py` imports `kym.model` (for
  `Cell`/`Attribute` types read via the store), `kym.storage.base.KnowledgeStore`,
  `kym.kernel.base`, `kym.kernel.likelihood`, and `kym.config` — no domain,
  no other kernel.
- **#3 (counts, not parameterizations):** `NaiveBayesKernel` reads
  `cell.mean(value)` directly on every call that needs it; nothing is cached
  as a kernel-specific parameterization in storage. `Cell.mean`'s smoothing
  is applied on every read, not cached or stored.
- **#4 (never hard-eliminate):** see resolution 5 — holds via two
  independent positive-factor guarantees (`prior_floor` in `init_belief`,
  `α` in `Cell.mean`), proven by dedicated tests for each.
- **#5, #6:** not reachable/modified at this layer (no new storage writes,
  no provenance logic in the kernel). Note `get_cell`'s prior-on-read
  guarantee (#5) is strengthened, not weakened, by Part 0: the synthesized
  ignorance cell now carries a correctly-bound `value_space`, so its `mean`
  is a real (uniform) distribution rather than an all-zero non-distribution.

## Doc drift noticed but NOT fixed (flagged for the user, out of this increment's scope)

- `architecture.md` §10's `SeedSource` prose still says `Learner.seed`
  "inherits... the floor ε," but §6/§8 (already updated for the α-smoothing
  change) now say explicitly "NO count floor... positivity is owned by α."
  Leftover stale text from before the smoothing edit; harmless to this
  increment (Milestone 1.5's job), but worth a follow-up doc pass.
- `architecture.md` §2's `Predicate` pseudocode (`clauses: list[tuple[str,
  set[str]]]`, `evaluate()`) no longer matches Milestone 1.0's shipped
  `kym/model/predicate.py` (`Predicate(ABC)` + `holds()`, concrete
  `AnswerEquals`). This looks unrelated to the smoothing change and outside
  this increment's touch surface (`NaiveBayesKernel` never calls
  `Predicate`); noted rather than silently fixed or silently ignored, since
  it's a real interface question for whoever picks up gating (Milestone 1.4).

## Out of scope this increment

`kym/engine/` (Milestone 1.4), `kym/learning/` (1.5), `kym/debug/` (1.6,
`summarize`'s only caller), toy proof (1.7), heavier kernels
(`kym_kernels/`, Phase 2), all domain work. No domain vocabulary in `kym/`.

## Exit for this increment

`uv run pytest` green — full suite passes, including: Part 0's reworked
`test_cell.py`/`test_memory.py`, Part A's renamed/extended
`test_kernel_base.py`, and Part B's new `test_likelihood.py`/
`test_naive_bayes.py`. `uv run ruff check kym tests` clean, `uv run ty check
kym` clean. No domain vocabulary introduced anywhere in `kym/`.
