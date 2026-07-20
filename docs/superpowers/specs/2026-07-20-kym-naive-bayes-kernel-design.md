# Milestone 1.3 — Default Kernel (`NaiveBayesKernel`)

**Date:** 2026-07-20
**Phase:** 1 (stabilize the core)
**Increment:** Milestone 1.3 — `NaiveBayesKernel` + `LikelihoodModel`/`SoftLikelihood`, plus a
required amendment to Milestone 1.2's `InferenceKernel` ABC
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

## Scope — this increment has two parts

**Part A — amend `kym/kernel/base.py` (Milestone 1.2's shipped code) to match
the current spec.** The ABC as built no longer matches `architecture.md` §4:
it still has `should_stop` (not `is_conclusive`) and lacks `summarize`. This
amendment is a prerequisite for Part B, not scope creep — `NaiveBayesKernel`
must implement the ABC as it currently stands to be instantiable at all.

**Part B — implement the default kernel:** `kym/kernel/likelihood.py`
(`LikelihoodModel` ABC + `SoftLikelihood`) and `kym/kernel/naive_bayes.py`
(`NaiveBayesBelief` + `NaiveBayesKernel`), per `architecture.md` §4.1 and
§11, with `NaiveBayesConfig` added to `kym/config.py`.

## Resolutions

Several points in `architecture.md` were approximate, silent, or structurally
underspecified for this milestone. All resolved during design review (a
mix of the user's direct edits to `architecture.md` and points settled in
this conversation):

1. **`init_belief` never starts a candidate at zero belief (invariant §8.4).**
   `architecture.md`'s "normalize the given priors dict" is silently
   hard-eliminating if a candidate is missing from `priors` or has a
   non-positive value — `update` can never recover a belief once it's
   exactly 0. Resolved: `init_belief` computes
   `effective_prior(o) = max(priors.get(o, 0.0), config.prior_floor)` for
   every `o` in `candidates` before normalizing. One expression handles
   missing, zero, and negative priors uniformly — no separate validation
   path. New config field: `NaiveBayesConfig.prior_floor: float = 1e-6`
   (added to `architecture.md` §11 as part of this spec's approval).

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

5. **Invariant #4 (never hard-eliminate) holds by construction, not by an
   extra floor.** `prior_floor` (resolution 1) keeps every initial belief
   `> 0`. `SoftLikelihood`'s range is `[0.15, 1.0]` — never `0`. The update
   rule `posterior(o) ∝ belief(o) · Σ_v mean(o,v)·likelihood(v,answer)` is
   therefore a product of two positive quantities for every `o`, for every
   answer, forever: no additional floor/epsilon mechanism is needed in
   `NaiveBayesKernel` itself. This becomes a test (see Tests, below), not an
   added code path.

6. **`is_conclusive`'s reason string:** `(True, "confident")` when
   `top_belief > config.confidence_threshold`; `(False, "")` otherwise. The
   tuple's second element is part of the frozen per-kernel contract, so it
   needs a pinned value, not just a truthy/falsy first element.

7. **`update` returns a new `NaiveBayesBelief`; never mutates `self` or the
   passed-in belief.** Required by CLAUDE.md's determinism rule (no hidden
   in-place state) and by the engine's usage pattern
   (`s.belief = kernel.update(...)`, per `architecture.md` §5).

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
| `kym/kernel/base.py` | **Modified** (Part A): `should_stop` → `is_conclusive` (rename only, same signature); add abstract `summarize(self, belief: BeliefState) -> dict[str, Any]` |
| `tests/kernel/test_kernel_base.py` | **Modified** (Part A): update the rename; add a test that a stub subclass omitting only `summarize` is uninstantiable (locks the new method's enforcement, since the file's existing abstractness test doesn't verify any specific method) |
| `kym/kernel/likelihood.py` | **New** (Part B): `LikelihoodModel(ABC)`, `SoftLikelihood(LikelihoodModel)` |
| `kym/kernel/naive_bayes.py` | **New** (Part B): `NaiveBayesBelief(BeliefState)`, `NaiveBayesKernel(InferenceKernel)` |
| `kym/config.py` | **New file** (Part B): `NaiveBayesConfig` (frozen dataclass) — per §11, kernel-owned config lives in the shared `kym/config.py`, not inside the kernel module |
| `tests/kernel/test_likelihood.py` | **New**: full 15-cell binary truth table + categorical cases |
| `tests/kernel/test_naive_bayes.py` | **New**: see Tests section |

## Tests

**`test_kernel_base.py` (Part A, modified):**
- Rename all `should_stop` references to `is_conclusive` in the existing 5
  tests (no behavior change, just the renamed abstract method).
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
- **#2 (dependency direction):** `kym/kernel/likelihood.py` imports only
  stdlib. `kym/kernel/naive_bayes.py` imports `kym.model` (for `Cell`/
  `Attribute` types read via the store), `kym.storage.base.KnowledgeStore`,
  `kym.kernel.base`, `kym.kernel.likelihood`, and `kym.config` — no domain,
  no other kernel.
- **#3 (counts, not parameterizations):** `NaiveBayesKernel` reads
  `cell.mean(value)` directly on every call that needs it; nothing is cached
  as a kernel-specific parameterization in storage.
- **#4 (never hard-eliminate):** see resolution 5 — holds by construction,
  proven by the invariant-guard test.
- **#5, #6:** not reachable/modified at this layer (no new storage writes,
  no provenance logic in the kernel).

## Out of scope this increment

`kym/engine/` (Milestone 1.4), `kym/learning/` (1.5), `kym/debug/` (1.6,
`summarize`'s only caller), toy proof (1.7), heavier kernels
(`kym_kernels/`, Phase 2), all domain work. No domain vocabulary in `kym/`.

## Exit for this increment

`uv run pytest` green (full suite: 44 from Milestones 1.0–1.2, minus/plus
whatever the Part A rename nets to, plus new likelihood + naive_bayes
tests), `uv run ruff check kym tests` clean, `uv run ty check kym` clean.
