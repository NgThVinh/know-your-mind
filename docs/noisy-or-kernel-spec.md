# Noisy-OR / QMR-DT Kernel — Implementation Reference

> **Phase 2 deliverable.** This kernel lives in `kym_kernels/noisy_or/`, outside the core.
> It implements `InferenceKernel` (defined in `kym/kernel/base.py`) and reads from
> `KnowledgeStore` — consuming the same raw counts as the default `NaiveBayesKernel`, with
> **no data migration**. The core `kym/` is never modified.

> **Pre-requisite:** this document assumes the reader has absorbed the kernel seam
> (`architecture.md` §4), the cell model (§2), the storage contract (§3), and the six invariants
> (§8). Those are not repeated here except where the noisy-OR kernel interacts with them
> differently from Naive Bayes.

---

## 1. Why a second kernel (problem statement)

The default `NaiveBayesKernel` carries two assumptions that are acceptable for food/jobs but
break in medical triage:

**Assumption 1 — single cause.** NB normalizes belief over objects as a mutually-exclusive
distribution: exactly one disease explains everything. Reality: a patient can have the flu *and*
hypertension simultaneously. A single-cause model cannot represent co-morbidity, cannot score
co-occurring diseases, and tends to over-concentrate belief on whichever single disease best
explains the full symptom picture — even when two simpler diseases together explain it better.

**Assumption 2 — conditional independence given a single cause.** NB treats symptoms as
independent given the disease. When symptoms are correlated (fever and chills, cough and sore
throat), NB double-counts the evidence, inflating confidence and distorting the ranking. In
medicine, symptom clusters are the norm, not the exception.

QMR-DT / noisy-OR resolves **both** by modeling diseases as independent binary switches (any
subset can be "on") and defining how **multiple active diseases combine** to produce symptoms.
This yields two emergent behaviors NB cannot produce:

- **Co-morbidity.** The model naturally represents "flu + hypertension" with independent
  marginals, not as a single hybrid entity.
- **Explaining-away.** Confirming one cause of a shared symptom *lowers* the posterior of
  competing causes — without being asked about them. This is the single most clinically important
  inference pattern the default kernel lacks.

---

## 2. Mathematical foundations

### 2.1 The generative model (how diseases produce symptoms)

The model is a two-layer directed graphical model (a bipartite Bayesian network):

```
Layer 1 (causes):     d₁   d₂   d₃  …  dₘ        ← diseases, each an independent binary switch
                       \   / \   / \
                        ↘↙    ↘↙    ↘
Layer 2 (findings):     f₁    f₂   …  fₙ          ← symptoms/signs, each a binary observation
```

Each disease `dᵢ` is independently present with prior probability `πᵢ`:

```
P(dᵢ = on) = πᵢ          (disease prevalence / base rate)
```

Each directed edge `dᵢ → fⱼ` carries a **causal strength** `qᵢⱼ`:

```
qᵢⱼ = P(fⱼ = on | only dᵢ is on, all other diseases off)
```

This is the probability that disease `dᵢ`, acting alone, causes symptom `fⱼ`. It is the
fundamental parameter of the model and maps to a single cell in the knowledge store.

### 2.2 The noisy-OR combination rule

Given a set of active diseases `S = {dᵢ : dᵢ = on}`, each independently "tries" to activate
symptom `fⱼ`. The symptom is **absent** only if **every** active cause fails to produce it
**and** no unknown external cause produces it:

```
P(fⱼ = off | S) = (1 − lⱼ) · ∏_{dᵢ ∈ S} (1 − qᵢⱼ)

P(fⱼ = on  | S) = 1 − (1 − lⱼ) · ∏_{dᵢ ∈ S} (1 − qᵢⱼ)
```

Where `lⱼ` is the **leak probability** — the chance that `fⱼ` appears due to causes outside the
model. This is the medical version of the `UNOBSERVED` / open-world mass: it reserves probability
for unknown causes and prevents any symptom likelihood from collapsing to zero.

**Key properties of the noisy-OR rule:**

- **OR-like:** any single active cause with `qᵢⱼ > 0` is *sufficient* to make `fⱼ` likely. More
  active causes → higher probability (the product of `(1 − qᵢⱼ)` shrinks).
- **Noisy:** each cause can *fail* to produce the symptom (probability `1 − qᵢⱼ`). This captures
  the clinical reality that not every flu patient has a cough.
- **Linear parameters:** the model needs only `O(edges)` parameters (`qᵢⱼ` per edge + `lⱼ` per
  symptom + `πᵢ` per disease), not `O(2^m)` for a full conditional table. This is what makes the
  model learnable.

### 2.3 The full joint

```
P(d₁…dₘ, f₁…fₙ) = [∏ᵢ P(dᵢ)] · [∏ⱼ P(fⱼ | parents(fⱼ) ∩ active)]
```

Where `P(fⱼ | …)` uses the noisy-OR formula above. The joint factorizes by the graph structure,
which is what makes inference (§4) tractable *in principle* — though exact computation is still
NP-hard because observed symptoms d-connect diseases through shared children.

### 2.4 Explaining-away (the killer feature, formalized)

Consider two diseases `d₁`, `d₂` both causing symptom `f`, and `f` is observed.

**Before observing `f`:** `d₁` and `d₂` are independent (their priors don't interact).

**After observing `f = on`:** both `d₁` and `d₂` become more likely (because `f` is evidence for
both). But they also become **negatively correlated**: knowing `d₁ = on` *explains* `f`, so the
need for `d₂` to also be on (to explain `f`) diminishes → `P(d₂ | f, d₁=on) < P(d₂ | f)`.

This is explaining-away. It is **not** a special rule we code; it **emerges from exact Bayesian
conditioning** on the noisy-OR structure. Any correct inference method (exact or approximate) will
produce it automatically. The test for a correct implementation is: confirming one cause of a
shared symptom measurably lowers the marginal of a competing cause.

### 2.5 When the noisy-OR assumptions break (honesty)

The noisy-OR rule assumes:

- **Symptoms are binary.** Multi-valued symptoms (severity levels, categorical outcomes) require
  extensions (noisy-MAX, or factoring a multi-valued symptom into binary indicators). For v1,
  reduce multi-valued attributes to binary at the kernel boundary (present/absent).
- **Causes combine via independent failure.** If two diseases *together* create a symptom that
  neither produces alone (synergistic interaction), noisy-OR underestimates the joint effect.
  Rare in practice for common-disease triage; note it as a known limitation.
- **Leak is disease-independent.** The leak `lⱼ` is a catch-all; if specific out-of-model causes
  are important, they should be added as explicit diseases.

---

## 3. Parameterization from the shared count substrate

This is the critical bridge: the store holds raw co-occurrence counts (Dirichlet cells) shared by
all kernels. The noisy-OR kernel must derive its parameters (`qᵢⱼ`, `lⱼ`, `πᵢ`) from those
counts **without modifying the store or violating invariant §8.3 (store counts, not
parameterizations)**. Parameterization is a private, read-time, kernel-internal step.

### 3.1 Priors `πᵢ` (disease prevalence)

Source: `KnowledgeStore.get_priors()` → `Prior.weight` (optionally stratified by age/sex via
`Prior.strata`). Identical to NB's use. Normalize into `[0, 1]` prevalence if stored as relative
weights.

### 3.2 Causal strengths `qᵢⱼ` (edge parameters)

The cell `(disease_i, symptom_j)` stores counts: `{yes: n_y, no: n_n}` with total
`N = n_y + n_n`. Using the smoothed `cell.mean("yes")` (§2 of `architecture.md`) gives:

```
q̂ᵢⱼ = cell.mean("yes")  =  (n_y + α) / (N + α·|V|)
```

This is a **direct, closed-form** estimator of the causal strength under the simplifying
assumption that the cell's counts came predominantly from cases where `dᵢ` was the *sole* active
disease. This assumption is exactly true for DDXPlus (each synthetic case has one pathology) and
approximately true when one disease dominates the clinical picture.

**When the assumption breaks** (counts come from cases with multiple active diseases): the raw
`mean` **overestimates** `qᵢⱼ` because other co-active diseases also contributed to the symptom
being present. The principled fix is an **EM refinement** (§3.4). For v1, start with the direct
estimator — it is adequate for the 49-disease DDXPlus scope and already superior to NB — and note
EM as a v2 refinement.

**Constraint:** `qᵢⱼ` must lie in `(0, 1)`. The smoothed mean guarantees `0 < q̂ᵢⱼ < 1` as long
as `α > 0`, which is true by core invariant §8.4 (PRIOR_ALPHA). No clamping needed — another
payoff of the core's Dirichlet smoothing design.

### 3.3 Leak `lⱼ` (per-symptom background rate)

The leak represents `P(symptom present | no modeled disease is active)`. Two estimation
strategies:

**Strategy A (data-driven):** if the seed data includes a "healthy" or "no-disease" baseline,
compute the symptom prevalence in that population. DDXPlus doesn't have this, but GBD/
epidemiological data can supply base rates for common symptoms.

**Strategy B (heuristic, good enough for v1):** set `lⱼ` to a small constant (e.g. `0.01` for
rare symptoms, `0.05–0.10` for common ones like fever). A domain-level config maps symptom
categories to leak tiers. This is clinically sensible: most symptoms have *some* chance of
appearing for reasons outside the model.

**Strategy C (from the counts):** if the store has a sentinel object representing "no disease" /
"healthy", its cells directly give `lⱼ = cell.mean("yes")` for each symptom.

For v1, use **B** with domain-configurable overrides, and add C when the data pipeline supports
a "healthy baseline" object.

**Constraint:** `lⱼ` must be in `(0, 1)`. The lower bound `> 0` is critical: a zero leak means
"this symptom is impossible without a modeled disease", which hard-eliminates all scenarios
where the symptom appeared for external reasons — violating the spirit of invariant §8.4.

### 3.4 EM refinement (deferred to v2)

When multi-disease cases are common in the training data, the direct estimator §3.2 overestimates
`q`. The standard fix:

**E-step:** given current `q, l, π`, compute the expected "responsibility" of each disease for
each observed symptom in each case (how much of the symptom's presence is attributable to
disease `i` vs. other active diseases vs. leak).

**M-step:** re-estimate `qᵢⱼ` as the frequency-weighted average responsibility of `dᵢ` for `fⱼ`
across cases where `dᵢ` was active.

Iterate. Converges to a local maximum of the data likelihood. This is a batch process over the
stored counts (not a per-session operation) and runs offline, writing refined `q` values into
a kernel-private parameter cache — **never back into the store** (invariant §8.3).

---

## 4. Inference (computing the posterior)

The core task: given observed symptoms (some present, some absent, some unasked), compute the
marginal posterior `P(dᵢ = on | evidence)` for each disease. Exact inference is NP-hard
(observed symptoms d-connect diseases through shared children, creating large cliques). The
kernel uses **approximate** methods.

### 4.1 The evidence set

At any point in a session, some symptoms have been asked and answered; the rest are unobserved.
The evidence set `E` partitions symptoms into three groups:

```
E⁺ = {fⱼ : user said "yes" / "probably yes"}       → fⱼ = on
E⁻ = {fⱼ : user said "no"  / "probably no" }       → fⱼ = off
E? = {fⱼ : not yet asked, or "unknown"}             → marginalize out
```

Hedged answers ("probably yes/no") can be handled as soft evidence (§4.5).

### 4.2 Method 1 — Mean-field variational (Jaakkola–Jordan) [RECOMMENDED for v1]

The posterior over all diseases is approximated by a **fully factorized** distribution:

```
Q(d₁…dₘ) = ∏ᵢ Q(dᵢ)     where Q(dᵢ = on) = μᵢ
```

The variational parameters `μᵢ` (one per disease) are optimized to minimize KL-divergence to the
true posterior, using coordinate-ascent updates derived specifically for the noisy-OR structure.

**Update rule for each `μᵢ`** (iterated until convergence):

```
For each disease dᵢ:
    log_odds_prior = log(πᵢ / (1 − πᵢ))

    contribution_from_present = 0
    for each fⱼ ∈ E⁺:
        # How much does dᵢ contribute to explaining fⱼ?
        # total_off_prob_without_i = probability fⱼ is off, excluding dᵢ's contribution
        total_off_prob_without_i = (1 − lⱼ) · ∏_{k ≠ i} (1 − qₖⱼ)^μₖ
        # dᵢ's marginal contribution
        contribution_from_present += log(1 − (1 − qᵢⱼ) · total_off_prob_without_i)
                                   − log(1 − total_off_prob_without_i)
        # (this is the log-ratio: how much more likely is fⱼ=on with dᵢ on vs off)

    contribution_from_absent = 0
    for each fⱼ ∈ E⁻:
        contribution_from_absent += μᵢ_term  ... [see full derivation below]

    log_odds_posterior = log_odds_prior + contribution_from_present + contribution_from_absent
    μᵢ = sigmoid(log_odds_posterior)
```

**Simplified practical form** (the version to implement):

For each symptom `fⱼ`, define:
```
ξⱼ = (1 − lⱼ) · ∏ₖ (1 − qₖⱼ)^μₖ        # expected probability fⱼ is off, given current μ
```

Then for each disease `dᵢ`, the update is:

```
Δᵢ = Σ_{fⱼ ∈ E⁺} log( (1 − ξⱼ·(1−qᵢⱼ)) / (1 − ξⱼ) )     # present symptoms: reward
    + Σ_{fⱼ ∈ E⁻} log( (1−qᵢⱼ) )                            # absent symptoms: penalty (direct)

μᵢ ← σ( log(πᵢ/(1−πᵢ)) + Δᵢ )
```

Wait — the absent-symptom term above is a further simplification. The exact variational form for
absent symptoms involves the ratio of `ξⱼ` with and without `dᵢ`'s contribution; the simplified
form treats absent symptoms as independent penalties. For v1, the simplified form is acceptable;
the full variational form is the v2 refinement.

**Convergence:** iterate updates for all `μᵢ` until `max|Δμ| < ε` (e.g. `ε = 1e-4`), or a
fixed number of iterations (e.g. 20). Convergence is typically fast (5–10 iterations) for the
network sizes we handle (≤ 50 diseases).

**Complexity per iteration:** `O(|diseases| × |observed symptoms|)`. With 50 diseases and 20
observed symptoms, each iteration is ~1000 operations — trivially fast.

### 4.3 Method 2 — Quickscore (exact on small networks)

> **Correction (verified during Part B planning, not yet reflected in the rest of this
> section):** the complexity direction below is backwards. Negative evidence (absent symptoms)
> is **exactly separable per-disease in closed form with zero enumeration** — verified
> numerically: brute-force-exact marginals for negative-only evidence match a direct closed-form
> per-disease log-odds update to full floating-point precision, because
> `P(fⱼ=off | x) = (1−lⱼ)·∏(1−qᵢⱼ)^{xᵢ}` has no "1 minus product" wrapper and is therefore
> log-linear in the disease indicators — no coupling across diseases, no subsets to enumerate.
> The real combinatorial coupling is in **positive** findings (the `1 − ∏(1−q)` structure below
> does *not* factor per-disease), matching the classical QMR-DT Quickscore algorithm (Heckerman
> 1989), which is exponential in `|E⁺|`, not `|E⁻|`. Exact inference (Quickscore or the free
> negative-evidence closed form) is **deferred past Part B v1** — v1 ships variational only, per
> this section's own v1 recommendation in §4.2. Revisit this section's exact procedure (steps 1-2
> below) if/when exact inference becomes its own follow-up slice.

Quickscore exploits the noisy-OR structure to compute **exact** `P(dᵢ | E⁺, E⁻)` without full
junction-tree inference. It works by:

1. Enumerate the `2^|E⁻|` subsets of *absent* symptoms (not diseases!) that could have been
   "explained away" — but because symptoms are binary and absent, this is tractable when `|E⁻|`
   is moderate.
2. For each subset, compute a closed-form contribution using the noisy-OR parameters.

**Complexity:** `O(2^|E⁻|)` — exponential in the number of **absent** observed symptoms. For a
session with ≤ 15 confirmed-absent symptoms, this is under 32k operations (fast). Beyond that, it
becomes impractical and the variational method (§4.2) takes over.

**Recommendation:** implement Quickscore as the primary method for small evidence sets (≤ 15
absent findings), with automatic fallback to variational for larger sets. Quickscore is exact and
produces the gold-standard explaining-away behavior; variational is approximate but scales.

### 4.4 Method 3 — Loopy Belief Propagation (alternative)

Loopy BP on the factor graph defined by the noisy-OR factors. Messages pass between disease nodes
and symptom factor nodes. Standard implementation; converges well on QMR-DT-style graphs (sparse,
two-layer). More complex to implement than variational, similar accuracy, less well-studied
convergence guarantees for this specific graph shape. **Not recommended for v1** unless there's
a strong reason to prefer it.

### 4.5 Soft / hedged answers

The core's response scale includes "probably yes", "probably no", "unknown". Mapping to the
noisy-OR evidence model:

| Response | Treatment |
|---|---|
| `yes` | Hard evidence: `fⱼ ∈ E⁺` |
| `no` | Hard evidence: `fⱼ ∈ E⁻` |
| `probably_yes` | Soft evidence: virtual observation with reduced weight (see below) |
| `probably_no` | Soft evidence: virtual observation with reduced weight |
| `unknown` | Not observed: `fⱼ ∈ E?` (marginalized out — no evidence) |

Soft evidence for "probably yes" can be handled by **Jeffrey's conditioning**: instead of
clamping `fⱼ = on`, condition on a virtual observation `P(fⱼ = on) = 0.8` (configurable). This
modifies the variational update by weighting `fⱼ`'s contribution by 0.8 in the `E⁺` sum and
0.2 in the `E⁻` sum. Similarly for "probably no" (weight 0.2 in `E⁺`, 0.8 in `E⁻`).

Alternatively (simpler for v1): map hedged answers to hard evidence with a note in the config:
`probably_yes → E⁺`, `probably_no → E⁻`. Loses nuance but avoids complicating the inference
loop. Acceptable because the system is already designed to be robust to imperfect answers.

### 4.6 Unasked symptoms (marginalization)

Symptoms in `E?` are simply not part of the evidence set — the noisy-OR model marginalizes them
out implicitly. The posterior `P(dᵢ | E⁺, E⁻)` does not reference `E?` at all. This is correct:
not having asked about a symptom should neither raise nor lower a disease's probability.

---

## 5. Information gain (question selection)

The engine calls `kernel.information_gain(attribute_id, belief)` for each eligible attribute and
picks the argmax. The kernel must return a float measuring "how much would asking this symptom
reduce uncertainty about the diseases?"

### 5.1 Uncertainty measure

For NB, uncertainty is the entropy of the normalized object distribution. For noisy-OR, there is
no single normalized distribution — diseases are independent switches. The analog is the **sum of
marginal entropies**:

```
H(belief) = Σᵢ H(μᵢ) = Σᵢ [−μᵢ log μᵢ − (1−μᵢ) log(1−μᵢ)]
```

This measures total remaining uncertainty across all diseases. It is zero when every disease is
either certainly on or certainly off; maximal when all are at 0.5.

### 5.2 Expected information gain

For a candidate symptom `fⱼ` (not yet asked):

```
IG(fⱼ) = H(current) − E[ H(after asking fⱼ) ]
       = H(current) − [ P(fⱼ=on) · H(belief | fⱼ=on) + P(fⱼ=off) · H(belief | fⱼ=off) ]
```

Where:
- `P(fⱼ = on)` is the **predictive probability** under the current belief:
  ```
  P(fⱼ = on) = 1 − (1 − lⱼ) · ∏ₖ (1 − qₖⱼ)^μₖ
  ```
- `H(belief | fⱼ = on)` is the sum of marginal entropies after a variational update with
  `fⱼ ∈ E⁺` (one extra iteration round to get updated `μ` values).
- Similarly for `H(belief | fⱼ = off)`.

**Cost:** each candidate symptom requires **two** hypothetical variational updates (one for
yes, one for no) to compute the hypothetical posteriors. With `K` candidate symptoms and `M`
diseases, total cost per turn is `O(K · I · M · |E|)` where `I` is variational iterations.
For 50 diseases, 30 candidate symptoms, 10 iterations, 20 evidence items: ~300k operations.
Still sub-second on modern hardware.

**Optimization (important for scaling):** only compute full IG for symptoms adjacent to
diseases with non-trivial marginals (`μᵢ > threshold`). Symptoms connected only to diseases
with `μᵢ ≈ 0` cannot produce meaningful information gain — skip them. This is the noisy-OR
analog of the NB "skip-uniform" optimization.

### 5.3 Top-K IG variant (practical)

If the differential has collapsed to a small set of plausible diseases (e.g. top-5 with `μ > 0.1`),
an alternative is to compute IG only over those diseases' entropies (ignore diseases already
at `μ ≈ 0`). Faster and focuses question selection on resolving the live differential.

---

## 6. Mapping to the `InferenceKernel` seam

Every method below implements a method from `kym/kernel/base.py` (`architecture.md` §4). The
engine calls these and nothing else.

### 6.1 `init_belief`

```python
def init_belief(self, candidates: set[str], priors: dict[str, float]) -> NoisyORBelief:
    # 1. Load priors πᵢ from priors dict (normalized to [0,1]; floor at prior_floor for safety)
    # 2. Parameterize: for each candidate disease, for each attribute (symptom), read the cell
    #    from the store and compute qᵢⱼ = cell.mean("yes"). Private — results stay in the kernel.
    # 3. Compute leak lⱼ per symptom (from config / sentinel object / heuristic)
    # 4. Initialize marginals μᵢ = πᵢ (prior belief, no evidence yet)
    # 5. Return NoisyORBelief(marginals, params, evidence=empty)
```

### 6.2 `update`

```python
def update(self, belief: NoisyORBelief, attribute_id: str, answer: str) -> NoisyORBelief:
    # 1. Map answer to evidence type (E⁺ / E⁻ / E? per §4.5)
    # 2. If E?: return belief unchanged (no evidence contributed)
    # 3. Add to evidence set
    # 4. Re-run variational inference (or Quickscore if |E⁻| ≤ threshold) over full evidence
    # 5. Return updated belief with new marginals
```

**Note:** re-running inference from scratch (not incrementally) on each update is the simplest
correct approach. Variational inference is fast enough for this. Incremental update is an
optimization for later.

### 6.3 `information_gain`

```python
def information_gain(self, attribute_id: str, belief: NoisyORBelief) -> float:
    # 1. If attribute already in evidence: return 0
    # 2. Compute P(fⱼ = on) under current belief (§5.2)
    # 3. Compute H(current) = sum of marginal entropies
    # 4. Hypothetical update with fⱼ=on → H_yes; hypothetical with fⱼ=off → H_no
    # 5. IG = H(current) - P(on)·H_yes - P(off)·H_no
    # 6. Return IG (non-negative; clamp at 0 for numerical safety)
```

### 6.4 `result`

```python
def result(self, belief: NoisyORBelief) -> KernelResult:
    # Return a KernelResult with:
    #   ranked: diseases sorted by μᵢ descending
    #   is_normalized: FALSE (these are independent marginals, not a probability distribution)
    #   meta: {"inference_method": "variational"|"quickscore", "iterations": n,
    #          "evidence_pos": |E⁺|, "evidence_neg": |E⁻|}
```

**The `is_normalized=False` flag** is how the agent/domain layer knows to render a
**differential diagnosis** (list of independent probabilities) rather than a single ranked guess.
The engine and debug layer pass `KernelResult` through without interpreting `is_normalized`.

### 6.5 `is_conclusive`

```python
def is_conclusive(self, belief: NoisyORBelief) -> tuple[bool, str]:
    # NOT "top > 90%" (that's NB's criterion and assumes mutual exclusion)
    # Instead: the differential is STABLE and NARROW.
    #   stable  = marginals changed less than δ on the last update
    #   narrow  = only k diseases have μ > significance_threshold (e.g. 0.05)
    # Returns (True, "differential_stable") or (False, "")
```

### 6.6 `advise_pruning`

```python
def advise_pruning(self, belief: NoisyORBelief) -> set[str] | None:
    # CONSERVATIVE — do NOT aggressively prune like NB.
    # A disease with μ ≈ 0.01 can rise sharply via explaining-away if a competing disease
    # is ruled out. Pruning it destroys that recovery path.
    # Strategy: keep diseases with μ > hard_floor (e.g. 1e-6) OR diseases adjacent to any
    # symptom in the current evidence set. Return None if no pruning is safe.
```

### 6.7 `summarize`

```python
def summarize(self, belief: NoisyORBelief) -> dict:
    # For debug: expose marginals as a plain dict (not the internal state)
    # {"marginals": {disease_id: μ, ...}, "evidence": {"pos": [...], "neg": [...]},
    #  "inference_method": "...", "iterations": n}
```

---

## 7. Belief state (kernel-private)

```python
# kym_kernels/noisy_or/belief.py
from kym.kernel.base import BeliefState

@dataclass
class NoisyORBelief(BeliefState):
    marginals: dict[str, float]           # μᵢ per disease
    evidence_pos: set[str]                # attribute_ids with answer = yes
    evidence_neg: set[str]                # attribute_ids with answer = no
    params: NoisyORParams                 # private parameterization (never leaves the kernel)
    _last_delta: float = 0.0              # max |Δμ| on last inference run (for is_conclusive)
```

**Opacity preserved:** the engine sees `NoisyORBelief` only as a `BeliefState` and never accesses
`.marginals` or any other field. Only `NoisyORKernel` methods touch the internals.

---

## 8. Parameters (kernel-private)

```python
# kym_kernels/noisy_or/params.py

@dataclass
class NoisyORParams:
    q: dict[tuple[str, str], float]       # q[(disease_id, attribute_id)] = causal strength
    leak: dict[str, float]                # leak[attribute_id] = background rate
    prior: dict[str, float]               # prior[disease_id] = prevalence πᵢ
    adjacency: dict[str, set[str]]        # adjacency[disease_id] = {connected attribute_ids}
                                          # (precomputed for fast iteration)
```

**Invariant §8.3 compliance:** `NoisyORParams` is computed at `init_belief` time by reading cells
from the store and calling `cell.mean("yes")`. It is held **inside** `NoisyORBelief`, never
written back to the store. The store continues to hold raw counts only.

---

## 9. Folder structure

```
kym_kernels/
└── noisy_or/
    ├── __init__.py
    ├── kernel.py            # NoisyORKernel(InferenceKernel) — the seam implementation
    ├── belief.py            # NoisyORBelief(BeliefState) — opaque to the engine
    ├── params.py            # NoisyORParams — private parameterization from counts
    ├── inference.py         # variational_update(), quickscore() — the math
    ├── information_gain.py  # noisy_or_ig() — IG over marginal entropies
    ├── config.py            # NoisyORConfig — kernel-specific tuning knobs
    └── README.md            # this file, or a summary pointing here
```

Dependencies: `kym_kernels/noisy_or/` imports from `kym.kernel.base`, `kym.model`, `kym.storage`.
It does **not** import from `kym.engine`, `kym.learning`, or `kym.debug`. Standard scientific
Python only (`numpy` for vectorized operations; no heavy frameworks).

---

## 10. Config

```python
# kym_kernels/noisy_or/config.py

@dataclass(frozen=True)
class NoisyORConfig:
    # Inference
    inference_method: str = "auto"            # "variational" | "quickscore" | "auto"
    quickscore_max_absent: int = 15           # fallback to variational above this
    variational_max_iter: int = 20
    variational_tol: float = 1e-4             # convergence: max |Δμ| < tol

    # Leak
    default_leak: float = 0.01                # lⱼ for symptoms without explicit leak config
    leak_overrides: dict[str, float] = field(default_factory=dict)   # per-symptom overrides

    # Stopping (is_conclusive)
    stability_delta: float = 0.01             # differential stable if max |Δμ| < this on last update
    significance_threshold: float = 0.05      # diseases with μ < this are "ruled out"
    narrow_k: int = 5                         # differential narrow if ≤ k diseases above significance

    # Pruning
    prune_hard_floor: float = 1e-6            # never prune above this marginal

    # Soft evidence
    hedge_weight: float = 0.8                 # P(true) for "probably_yes"; 1−this for "probably_no"

    # Safety (kernel-level, in addition to domain-level red flags)
    prior_floor: float = 1e-6                 # minimum πᵢ (no disease starts at exactly 0)
```

---

## 11. Implementation plan

| Step | Deliverable | Notes |
|---|---|---|
| 0 | **Scaffold** | Package structure, `NoisyORConfig`, `NoisyORParams`, `NoisyORBelief`. No math yet. |
| 1 | **Parameterization** | `init_belief`: read cells → `q = cell.mean("yes")`, configure leaks, build adjacency. Test: params are in (0,1), adjacency matches non-trivial cells. |
| 2 | **Variational inference** | `inference.py`: the coordinate-ascent loop (§4.2). Test: on a toy 3-disease/5-symptom network with known ground truth, marginals converge within tolerance. |
| 3 | **Update + evidence** | `kernel.update`: add evidence, re-run inference. Test: observing a symptom raises connected diseases' marginals. |
| 4 | **Explaining-away** | Test (the critical one): two diseases share a symptom; observe symptom; confirm disease A → disease B's marginal drops. If this test fails, the inference is wrong. |
| 5 | **Information gain** | `information_gain.py`: hypothetical updates, marginal entropy. Test: IG is non-negative; the symptom that best splits the current differential scores highest. |
| 6 | **Quickscore** | Exact inference for small `|E⁻|`. Test: matches variational on small cases. |
| 7 | **Full seam** | `is_conclusive`, `advise_pruning`, `summarize`, `result`. Test: engine runs a full session with `NoisyORKernel` — same loop, different kernel, no core change. |
| 8 | **Swap test** | Load a toy store, run the same session with `NaiveBayesKernel` and `NoisyORKernel`. Both produce sane (though different) results. **No data migration.** |

### Key tests (expanded)

**Explaining-away (step 4):** this is the acid test. Setup: diseases `flu` and `dengue` both
cause `fever`. Seed cells with high `q` for both edges.
1. Start session; observe `fever = yes`. Both `μ_flu` and `μ_dengue` rise.
2. Then observe a flu-specific symptom (`runny_nose = yes`). `μ_flu` rises further; `μ_dengue`
   **drops** (flu now explains the fever, reducing the need for dengue). Assert `μ_dengue` after
   step 2 < `μ_dengue` after step 1.

**No-migration swap (step 8):** same `InMemoryStore` instance, same seed. Construct
`InferenceEngine` with NB kernel → run session → note result. Construct with noisy-OR kernel →
run same session (same answers) → note result. Both produce ranked output (NB normalized,
noisy-OR not); the store is unchanged. This proves the kernel seam and invariant §8.3.

---

## 12. Relationship to the core (what this kernel does NOT touch)

| Concern | Owner | Noisy-OR kernel's role |
|---|---|---|
| Cell storage, counts, provenance | `kym/storage`, `kym/learning` | **reads** cells; never writes |
| Gating / preconditions | `kym/engine` | not involved (gating uses answer history, not belief) |
| Learning / count updates | `kym/learning` | not involved (learning is kernel-agnostic) |
| Debug / explain | `kym/debug` | provides `summarize()` hook only |
| Session loop / stopping | `kym/engine` | engine calls kernel methods; kernel doesn't drive the loop |
| Domain safety (red flags) | `kyh_triage/safety` | not involved (safety is above the kernel) |

If implementing this kernel requires modifying anything in `kym/`, the seam is wrong. Fix the
seam in `kym/kernel/base.py` (a Phase 1 interface change, reviewed) — do not work around it by
reaching into the core.

---

## 13. Open questions / future work

- **Multi-valued symptoms.** The noisy-OR model is natively binary. Multi-valued attributes
  (e.g. pain severity: mild/moderate/severe) can be binarized at the kernel boundary
  (present/absent) for v1. A noisy-MAX extension generalizes to ordered multi-valued outcomes
  if needed later.
- **EM parameter refinement** (§3.4). The direct `cell.mean` estimator is adequate for
  single-disease seed data (DDXPlus). When multi-disease training cases are available, EM
  debiases `q` — an offline batch process, kernel-private.
- **Temporal symptoms.** "The fever started 3 days ago" carries information the current model
  doesn't use. Could be modeled as separate time-bucketed binary symptoms (fever_acute,
  fever_chronic) — a schema concern, not a kernel concern.
- **Inhibitory edges.** Some diseases *prevent* symptoms (e.g. analgesics masking pain). The
  noisy-OR only models excitatory causes. A noisy-AND-OR extension handles this but adds
  complexity. Not planned for v1.
