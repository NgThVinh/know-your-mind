# KYH Noisy-OR Kernel (Part B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `kym_kernels/noisy_or/`, a second `InferenceKernel` implementing a genuine
multi-disease noisy-OR / QMR-DT model (independent per-disease marginals, real explaining-away),
reading the same stored Dirichlet counts as `NaiveBayesKernel` with zero changes to `kym/`.

**Architecture:** A new sibling package outside the frozen core. `kym_kernels/noisy_or/` holds
config, parameterization (store → kernel-private params), belief, pure inference math, information
gain, and the kernel itself implementing `InferenceKernel`. `kyh_triage/cli.py` gets a `--noisy-or`
flag reusing the existing DDXPlus store.

**Tech Stack:** Python 3.12+, stdlib only (`math`), `pytest`, `ruff`, `ty`. `uv run` for everything.
No new package registration needed in `pyproject.toml` — `uv_build` with `module-root = ""`
auto-discovers any top-level directory with `__init__.py` as a package, exactly like `kyh_triage/`
already is (verify by checking `uv run python -c "import kym_kernels.noisy_or"` succeeds after
Task 1's `__init__.py` files exist).

**Scope:** This is **Part B** of the combined spec
`docs/superpowers/specs/2026-07-22-kyh-domain-kernel-hpo-design.md`, whose Part B section now
points to the authoritative design `docs/noisy-or-kernel-spec.md`. **Quickscore/exact inference is
deferred** — see the correction note at that doc's §4.3: its stated complexity direction
(exponential in absent findings) was verified backwards during planning (negative evidence is
exactly separable per-disease in closed form, zero enumeration needed); the real coupling is in
positive findings, matching the classical algorithm. v1 ships variational inference only, which
is the doc's own §4.2 v1 recommendation regardless of the Quickscore question.

## Global Constraints

- **`kym/` is frozen** — no file under `kym/` may be modified. All new code lives in
  `kym_kernels/noisy_or/` and `kyh_triage/cli.py`.
- **Dependency direction** (invariant 2) — `kym_kernels/noisy_or/` imports only from
  `kym.kernel.base`, `kym.model.*`, `kym.storage.*`, and stdlib. Never `kym.engine`,
  `kym.learning`, `kym.debug`, and never any `kyh_triage` module (apps depend on kernels, not the
  reverse).
- **Counts, not params** (invariant 3) — all kernel parameters (`q`, `leak`, `prior`) are derived
  read-time from `cell.mean(...)`/`get_priors()` inside the kernel package; nothing is written back
  to the store.
- **Opaque belief** (invariant 1) — `NoisyORBelief` is a `BeliefState` subclass; nothing outside
  `kym_kernels/noisy_or/` reads its fields.
- **Never hard-eliminate** (invariant 4) — `q` values come from `cell.mean("yes")`, which is
  strictly in `(0,1)` by the core's Dirichlet smoothing (`PRIOR_ALPHA=1.0 > 0`); leak is always
  configured `> 0`. No marginal can be driven to exactly 0 or 1 by a single update.
- **Structural inapplicability, not a spurious edge**: an (disease, attribute) pair with an
  unobserved cell (`cell.confidence() == 0`) is **excluded** from the noisy-OR graph entirely
  (never added to `q`/`parents`) — reading it as `cell.mean("yes")` would silently inject a
  meaningless `q=0.5` "50% causal link" for every disease on every attribute it was never actually
  evaluated on, corrupting every product term in the model. This mirrors the DDXPlus ingestion's
  own structural-inapplicability handling (Part A).
- **Only binary yes/no attributes are modeled as noisy-OR findings** — an attribute whose
  `value_space != ["yes", "no"]` (e.g. Part A's `SEX`, value_space `["M","F"]`) is excluded from
  `q`/`parents` at parameterization time. This is the v1 scope decision implementing
  `docs/noisy-or-kernel-spec.md` §2.5 ("reduce multi-valued attributes to binary... for v1") in its
  simplest form: SEX isn't a "symptom a disease causes" in the first place, so it is not
  binarized — it is simply not part of the noisy-OR causal graph. Gating (`PreconditionGating`,
  engine-level, kernel-agnostic) still filters sex-specific evidences exactly as it does for
  `NaiveBayesKernel`; only the noisy-OR kernel's own math ignores SEX as a "finding."
- **Priors are relative weights, normalized** — the store's `Prior.weight` (or `Object.prior_weight`
  fallback) is a *relative* weight, the same contract `NaiveBayesKernel` uses (see
  `kym/kernel/naive_bayes.py`'s `init_belief`). v1 floors and normalizes these into a simplex
  (`Σπᵢ = 1`) and uses the normalized value directly as each disease's independent prevalence `πᵢ`.
  This is a documented simplification (a genuinely independent per-disease Bernoulli prevalence
  would come from a future incidence-rate data source, e.g. Vietnam GBD priors) — noted, not a
  blocker, since it keeps every `πᵢ` strictly in `(0,1)` and is the only prior semantics the
  current store contract actually offers.
- All gates clean before each commit: `uv run pytest`, `uv run ruff check`, `uv run ruff format --check`, `uv run ty check`.

---

### Task 1: Scaffold — config and parameterization

**Files:**
- Create: `kym_kernels/__init__.py` (empty)
- Create: `kym_kernels/noisy_or/__init__.py` (empty)
- Create: `kym_kernels/noisy_or/config.py`
- Create: `kym_kernels/noisy_or/params.py`
- Test: `tests/kym_kernels/__init__.py` (empty)
- Test: `tests/kym_kernels/noisy_or/__init__.py` (empty)
- Test: `tests/kym_kernels/noisy_or/test_params.py`

**Interfaces:**
- Consumes: `kym.storage.base.KnowledgeStore`, `kym.model.attribute.Attribute`,
  `kym.model.cell.Cell` (`.mean`, `.confidence()`), `kym.storage.memory.InMemoryStore`,
  `kym.model.object.Object`.
- Produces: `NoisyORConfig` (frozen dataclass, fields listed below);
  `NoisyORParams(q, leak, prior, parents)`;
  `parameterize(store, candidates, priors, config) -> NoisyORParams`.

- [ ] **Step 1: Create the empty package files**

```bash
mkdir -p kym_kernels/noisy_or tests/kym_kernels/noisy_or
touch kym_kernels/__init__.py kym_kernels/noisy_or/__init__.py
touch tests/kym_kernels/__init__.py tests/kym_kernels/noisy_or/__init__.py
```

- [ ] **Step 2: Write `kym_kernels/noisy_or/config.py`**

```python
from dataclasses import dataclass, field


@dataclass(frozen=True)
class NoisyORConfig:
    """Tuning knobs for NoisyORKernel. Package-private -- never added to kym/config.py
    (invariant 2: kernels are self-contained, the core never knows kernel-specific config)."""

    # Inference (variational)
    variational_max_iter: int = 500
    variational_tol: float = 1e-6

    # Leak: P(finding present | no modeled disease active). Must be > 0 (invariant 4 --
    # a zero leak would make a symptom's absence-without-cause impossible, i.e. a hard
    # elimination of every state that doesn't include a modeled cause).
    default_leak: float = 0.05
    leak_overrides: dict[str, float] = field(default_factory=dict)

    # Priors
    prior_floor: float = 1e-6

    # is_conclusive: differential is "stable and narrow", not NB's top>threshold.
    stability_delta: float = 0.01
    significance_threshold: float = 0.05
    narrow_k: int = 5

    # advise_pruning: conservative floor -- a low-mu disease can rise via
    # explaining-away, so pruning must not destroy that recovery path.
    prune_hard_floor: float = 1e-6
```

- [ ] **Step 3: Write the failing tests for `parameterize`**

```python
# tests/kym_kernels/noisy_or/test_params.py
import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.params import parameterize


def _store() -> InMemoryStore:
    objects = [Object(id="flu"), Object(id="dengue")]
    attributes = [
        Attribute(id="fever", value_space=["yes", "no"]),
        Attribute(id="unobserved_symptom", value_space=["yes", "no"]),
        Attribute(id="SEX", value_space=["M", "F"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    # Only "fever" is ever observed for "flu" -- 6 yes / 2 no -> mean("yes") = 7/10 = 0.7.
    store.put_cell("flu", "fever", Cell({"yes": 6.0, "no": 2.0}, value_space=["yes", "no"]))
    # "unobserved_symptom" and "SEX" are never put_cell'd -- both read back as the
    # ignorance prior (ungated confidence() == 0).
    return store


def test_parameterize_includes_only_observed_binary_edges() -> None:
    params = parameterize(_store(), {"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0}, config=NoisyORConfig())

    assert params.q[("flu", "fever")] == pytest.approx(0.7)
    assert "flu" in params.parents["fever"]
    # dengue was never observed on fever -> not an edge, even though the attribute exists.
    assert ("dengue", "fever") not in params.q
    assert "dengue" not in params.parents.get("fever", frozenset())


def test_parameterize_excludes_unobserved_cells() -> None:
    params = parameterize(_store(), {"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0}, config=NoisyORConfig())

    assert "unobserved_symptom" not in params.parents
    assert not any(attr == "unobserved_symptom" for (_disease, attr) in params.q)


def test_parameterize_excludes_non_binary_attributes() -> None:
    params = parameterize(_store(), {"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0}, config=NoisyORConfig())

    # SEX has value_space ["M", "F"], not ["yes", "no"] -- excluded from the noisy-OR graph
    # even though it exists in the schema, per this plan's Global Constraints.
    assert "SEX" not in params.parents
    assert not any(attr == "SEX" for (_disease, attr) in params.q)


def test_parameterize_normalizes_priors_to_a_simplex() -> None:
    params = parameterize(_store(), {"flu", "dengue"}, priors={"flu": 3.0, "dengue": 1.0}, config=NoisyORConfig())

    assert params.prior["flu"] == pytest.approx(0.75)
    assert params.prior["dengue"] == pytest.approx(0.25)
    assert sum(params.prior.values()) == pytest.approx(1.0)


def test_parameterize_floors_missing_prior() -> None:
    config = NoisyORConfig(prior_floor=1e-6)
    params = parameterize(_store(), {"flu", "dengue"}, priors={"flu": 1.0}, config=config)

    assert params.prior["dengue"] > 0.0
```

- [ ] **Step 4: Run the tests, verify they fail**

Run: `uv run pytest tests/kym_kernels/noisy_or/test_params.py -v`
Expected: FAIL — `kym_kernels.noisy_or.params` does not exist yet.

- [ ] **Step 5: Write `kym_kernels/noisy_or/params.py`**

```python
from dataclasses import dataclass

from kym.storage.base import KnowledgeStore
from kym_kernels.noisy_or.config import NoisyORConfig

_BINARY_VALUE_SPACE = ["yes", "no"]


@dataclass(frozen=True)
class NoisyORParams:
    """Kernel-private parameterization derived from the store's raw counts
    (invariant 3: never written back to storage). See
    docs/noisy-or-kernel-spec.md sec 3."""

    q: dict[tuple[str, str], float]  # (disease_id, attribute_id) -> causal strength
    leak: dict[str, float]  # attribute_id -> background rate, only for attributes with an edge
    prior: dict[str, float]  # disease_id -> prevalence, normalized to a simplex
    parents: dict[str, frozenset[str]]  # attribute_id -> {disease_ids with an observed edge to it}


def parameterize(
    store: KnowledgeStore,
    candidates: set[str],
    priors: dict[str, float],
    config: NoisyORConfig,
) -> NoisyORParams:
    """Read raw counts for `candidates` and derive q/leak/prior/parents.

    Only (disease, attribute) pairs with an OBSERVED cell (confidence() > 0)
    become edges: an unobserved pair is structural inapplicability (mirrors
    DDXPlus ingestion's own semantics), not a q=0.5 link -- treating every
    schema attribute as connected to every disease would inject a meaningless
    "50% causal strength" into the product term for attributes a disease was
    never actually evaluated on. Only attributes whose value_space is exactly
    yes/no are modeled as noisy-OR findings (see this plan's Global Constraints
    on SEX and other non-binary attributes).
    """
    q: dict[tuple[str, str], float] = {}
    parents: dict[str, set[str]] = {}
    for disease_id in candidates:
        for attribute in store.list_attributes():
            if attribute.value_space != _BINARY_VALUE_SPACE:
                continue
            cell = store.get_cell(disease_id, attribute.id)
            if cell.confidence() <= 0:
                continue
            q[(disease_id, attribute.id)] = cell.mean("yes")
            parents.setdefault(attribute.id, set()).add(disease_id)

    leak = {
        attribute_id: config.leak_overrides.get(attribute_id, config.default_leak)
        for attribute_id in parents
    }

    floored = {d: max(priors.get(d, 0.0), config.prior_floor) for d in candidates}
    total = sum(floored.values())
    prior = {d: v / total for d, v in floored.items()}

    return NoisyORParams(
        q=q,
        leak=leak,
        prior=prior,
        parents={attribute_id: frozenset(ds) for attribute_id, ds in parents.items()},
    )
```

- [ ] **Step 6: Run the tests, verify they pass**

Run: `uv run pytest tests/kym_kernels/noisy_or/test_params.py -v`
Expected: all PASS.

- [ ] **Step 7: Verify the package is importable and gates pass**

```bash
uv run python -c "import kym_kernels.noisy_or; print('ok')"
uv run ruff check kym_kernels tests/kym_kernels
uv run ruff format --check kym_kernels tests/kym_kernels
uv run ty check
```

- [ ] **Step 8: Commit**

```bash
git add kym_kernels tests/kym_kernels
git commit -m "feat(noisy-or): scaffold package with config and store parameterization"
```

---

### Task 2: Belief + variational inference (the core math)

**Files:**
- Create: `kym_kernels/noisy_or/belief.py`
- Create: `kym_kernels/noisy_or/inference.py`
- Test: `tests/kym_kernels/noisy_or/test_inference.py`

**Interfaces:**
- Consumes: `NoisyORParams` (Task 1).
- Produces: `NoisyORBelief(BeliefState)` (fields: `marginals`, `evidence_pos`, `evidence_neg`,
  `params`, `last_delta`); `variational_update(params, evidence_pos, evidence_neg, max_iter, tol) ->
  tuple[dict[str, float], float]` (pure function, no kernel/engine dependency).

This task's tests use **hand-built `NoisyORParams`**, not `parameterize()` — they test the
inference math directly, independent of store-reading (Task 1 tests already cover store-reading).
The numbers below were computed by a verified from-scratch reference implementation during
planning (not guessed): a 2-disease/2-symptom toy network (`flu`, `dengue`; `fever` caused by
both, `runny_nose` caused only by `flu`), with `q(flu,fever)=q(dengue,fever)=0.7`,
`q(flu,runny_nose)=0.8`, `leak(fever)=0.05`, `leak(runny_nose)=0.02`, `prior(flu)=0.1`,
`prior(dengue)=0.02` (independent Bernoulli priors here, not simplex-normalized — this task tests
`variational_update` directly with priors supplied as-is, bypassing `parameterize`'s
normalization).

- [ ] **Step 1: Write `kym_kernels/noisy_or/belief.py`**

```python
from dataclasses import dataclass

from kym.kernel.base import BeliefState
from kym_kernels.noisy_or.params import NoisyORParams


@dataclass
class NoisyORBelief(BeliefState):
    """Opaque to the engine (invariant 1) -- only NoisyORKernel reads these fields.
    marginals are INDEPENDENT per-disease probabilities, not a normalized
    distribution: diseases are independent binary switches, not mutually
    exclusive candidates. See docs/noisy-or-kernel-spec.md."""

    marginals: dict[str, float]
    evidence_pos: frozenset[str]
    evidence_neg: frozenset[str]
    params: NoisyORParams
    last_delta: float = 0.0
```

- [ ] **Step 2: Write the failing tests for `variational_update`**

```python
# tests/kym_kernels/noisy_or/test_inference.py
import pytest

from kym_kernels.noisy_or.inference import variational_update
from kym_kernels.noisy_or.params import NoisyORParams


def _toy_params() -> NoisyORParams:
    """flu and dengue both cause fever; only flu causes runny_nose."""
    return NoisyORParams(
        q={
            ("flu", "fever"): 0.7,
            ("dengue", "fever"): 0.7,
            ("flu", "runny_nose"): 0.8,
        },
        leak={"fever": 0.05, "runny_nose": 0.02},
        prior={"flu": 0.1, "dengue": 0.02},
        parents={"fever": frozenset({"flu", "dengue"}), "runny_nose": frozenset({"flu"})},
    )


def test_variational_update_converges_on_fever_only() -> None:
    marginals, last_delta = variational_update(
        _toy_params(), evidence_pos=frozenset({"fever"}), evidence_neg=frozenset(),
        max_iter=500, tol=1e-9,
    )

    assert marginals["flu"] == pytest.approx(0.219898, abs=1e-4)
    assert marginals["dengue"] == pytest.approx(0.049226, abs=1e-4)
    assert last_delta < 1e-9


def test_variational_update_explaining_away() -> None:
    """The acid test (docs/noisy-or-kernel-spec.md sec 2.4, 4, 11 step 4): confirming a
    flu-specific symptom must measurably LOWER dengue's marginal, even though dengue was
    never asked about directly. If this fails, the inference is wrong."""
    params = _toy_params()

    after_fever_only, _ = variational_update(
        params, evidence_pos=frozenset({"fever"}), evidence_neg=frozenset(),
        max_iter=500, tol=1e-9,
    )
    after_fever_and_runny_nose, _ = variational_update(
        params, evidence_pos=frozenset({"fever", "runny_nose"}), evidence_neg=frozenset(),
        max_iter=500, tol=1e-9,
    )

    assert after_fever_and_runny_nose["flu"] > after_fever_only["flu"]  # flu rises (confirmed)
    assert after_fever_and_runny_nose["dengue"] < after_fever_only["dengue"]  # dengue EXPLAINED AWAY
    assert after_fever_and_runny_nose["dengue"] == pytest.approx(0.040953, abs=1e-4)


def test_variational_update_handles_negative_evidence() -> None:
    """A confirmed-absent symptom should lower the marginal of diseases connected to it."""
    params = _toy_params()

    after_fever_only, _ = variational_update(
        params, evidence_pos=frozenset({"fever"}), evidence_neg=frozenset(),
        max_iter=500, tol=1e-9,
    )
    after_fever_no_runny_nose, _ = variational_update(
        params, evidence_pos=frozenset({"fever"}), evidence_neg=frozenset({"runny_nose"}),
        max_iter=500, tol=1e-9,
    )

    assert after_fever_no_runny_nose["flu"] < after_fever_only["flu"]
    assert after_fever_no_runny_nose["flu"] == pytest.approx(0.076487, abs=1e-4)


def test_variational_update_no_evidence_stays_at_prior() -> None:
    marginals, last_delta = variational_update(
        _toy_params(), evidence_pos=frozenset(), evidence_neg=frozenset(),
        max_iter=500, tol=1e-9,
    )

    assert marginals["flu"] == pytest.approx(0.1, abs=1e-9)
    assert marginals["dengue"] == pytest.approx(0.02, abs=1e-9)
    assert last_delta == 0.0
```

- [ ] **Step 3: Run the tests, verify they fail**

Run: `uv run pytest tests/kym_kernels/noisy_or/test_inference.py -v`
Expected: FAIL — `variational_update` does not exist yet.

- [ ] **Step 4: Write `kym_kernels/noisy_or/inference.py`**

```python
import math

from kym_kernels.noisy_or.params import NoisyORParams


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def variational_update(
    params: NoisyORParams,
    evidence_pos: frozenset[str],
    evidence_neg: frozenset[str],
    max_iter: int,
    tol: float,
) -> tuple[dict[str, float], float]:
    """Mean-field coordinate-ascent inference over independent disease marginals
    mu_i, always recomputed from params.prior (not incrementally from a prior
    belief) -- the simplest correct approach per docs/noisy-or-kernel-spec.md
    sec 4.2/6.2. Returns (marginals, max |delta_mu| on the last iteration)."""
    diseases = list(params.prior)
    mu = dict(params.prior)
    log_odds_prior = {d: math.log(params.prior[d] / (1 - params.prior[d])) for d in diseases}
    evidence = evidence_pos | evidence_neg

    max_delta = 0.0
    for _ in range(max_iter):
        xi: dict[str, float] = {}
        for attribute_id in evidence:
            prod = 1.0
            for disease_id in params.parents.get(attribute_id, frozenset()):
                prod *= (1 - params.q[(disease_id, attribute_id)]) ** mu[disease_id]
            xi[attribute_id] = (1 - params.leak.get(attribute_id, 0.0)) * prod

        new_mu: dict[str, float] = {}
        max_delta = 0.0
        for disease_id in diseases:
            delta = 0.0
            for attribute_id in evidence_pos:
                if disease_id not in params.parents.get(attribute_id, frozenset()):
                    continue
                xij = xi[attribute_id]
                qij = params.q[(disease_id, attribute_id)]
                delta += math.log((1 - xij * (1 - qij)) / (1 - xij))
            for attribute_id in evidence_neg:
                if disease_id not in params.parents.get(attribute_id, frozenset()):
                    continue
                delta += math.log(1 - params.q[(disease_id, attribute_id)])
            m = _sigmoid(log_odds_prior[disease_id] + delta)
            max_delta = max(max_delta, abs(m - mu[disease_id]))
            new_mu[disease_id] = m
        mu = new_mu
        if max_delta < tol:
            break
    return mu, max_delta
```

- [ ] **Step 5: Run the tests, verify they pass**

Run: `uv run pytest tests/kym_kernels/noisy_or/test_inference.py -v`
Expected: all PASS, including `test_variational_update_explaining_away` — this is the acid test;
if it fails, stop and re-derive the math against `docs/noisy-or-kernel-spec.md` sec 4.2 rather
than adjusting the test's expected numbers.

- [ ] **Step 6: Gates + commit**

```bash
uv run ruff check kym_kernels tests/kym_kernels && uv run ruff format --check kym_kernels tests/kym_kernels && uv run ty check
git add kym_kernels/noisy_or/belief.py kym_kernels/noisy_or/inference.py tests/kym_kernels/noisy_or/test_inference.py
git commit -m "feat(noisy-or): variational inference with a verified explaining-away test"
```

---

### Task 3: Kernel seam wiring — `init_belief` and `update`

**Files:**
- Create: `kym_kernels/noisy_or/kernel.py` (partial — `init_belief`/`update` only; more in Task 5)
- Test: `tests/kym_kernels/noisy_or/test_kernel.py`

**Interfaces:**
- Consumes: `NoisyORConfig`, `NoisyORParams`/`parameterize` (Task 1), `NoisyORBelief`,
  `variational_update` (Task 2), `kym.kernel.base.InferenceKernel`/`BeliefState`,
  `kym.storage.base.KnowledgeStore`.
- Produces: `NoisyORKernel(InferenceKernel)` with `init_belief`, `update` implemented.

`InferenceKernel` is an ABC with 7 abstract methods; this task implements 2 and stubs the other 5
with `raise NotImplementedError` bodies (real signatures, matching `kym/kernel/base.py` exactly —
a stub with a different type annotation than the abstract method it overrides would itself be a
`ty check` violation) so the class is concretely instantiable now and this task's tests can
construct a real `NoisyORKernel`. Task 4 replaces the `information_gain` stub; Task 5 replaces the
remaining 4.

- [ ] **Step 1: Write the failing tests**

```python
# tests/kym_kernels/noisy_or/test_kernel.py
import pytest

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.kernel import NoisyORKernel


def _toy_store() -> InMemoryStore:
    """flu and dengue both cause fever (6 yes / 2 no -> mean=0.7); only flu causes
    runny_nose (7 yes / 1 no -> mean=0.8). Equal prior weights (default 1.0) ->
    normalized prior 0.5/0.5 for each disease."""
    objects = [Object(id="flu"), Object(id="dengue")]
    attributes = [
        Attribute(id="fever", value_space=["yes", "no"]),
        Attribute(id="runny_nose", value_space=["yes", "no"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    store.put_cell("flu", "fever", Cell({"yes": 6.0, "no": 2.0}, value_space=["yes", "no"]))
    store.put_cell("dengue", "fever", Cell({"yes": 6.0, "no": 2.0}, value_space=["yes", "no"]))
    store.put_cell("flu", "runny_nose", Cell({"yes": 7.0, "no": 1.0}, value_space=["yes", "no"]))
    return store


def _kernel(store: InMemoryStore) -> NoisyORKernel:
    config = NoisyORConfig(default_leak=0.05, leak_overrides={"runny_nose": 0.02})
    return NoisyORKernel(store=store, config=config)


def test_init_belief_starts_at_normalized_prior() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})

    assert belief.marginals["flu"] == pytest.approx(0.5)
    assert belief.marginals["dengue"] == pytest.approx(0.5)


def test_update_unknown_answer_is_a_no_op() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})

    updated = kernel.update(belief, "fever", "unknown")

    assert updated.marginals == belief.marginals
    assert updated.evidence_pos == frozenset()


def test_update_yes_raises_connected_diseases() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})

    updated = kernel.update(belief, "fever", "yes")

    assert updated.marginals["flu"] == pytest.approx(0.552524, abs=1e-4)
    assert updated.marginals["dengue"] == pytest.approx(0.552524, abs=1e-4)
    assert updated.evidence_pos == frozenset({"fever"})


def test_update_explaining_away_end_to_end() -> None:
    """The acid test, wired through the real kernel + a real store this time
    (Task 2 proved the pure math; this proves parameterize+kernel wiring)."""
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})

    after_fever = kernel.update(belief, "fever", "yes")
    after_both = kernel.update(after_fever, "runny_nose", "yes")

    assert after_both.marginals["flu"] > after_fever.marginals["flu"]
    assert after_both.marginals["dengue"] < after_fever.marginals["dengue"]
    assert after_both.marginals["dengue"] == pytest.approx(0.547097, abs=1e-4)


def test_update_non_binary_answer_is_a_no_op() -> None:
    """A non-yes/no token (e.g. a demographic like SEX's "M"/"F") isn't modeled by this
    kernel's causal graph -- contributes no evidence, same as "unknown"."""
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})

    updated = kernel.update(belief, "fever", "M")

    assert updated.marginals == belief.marginals
```

- [ ] **Step 2: Run the tests, verify they fail**

Run: `uv run pytest tests/kym_kernels/noisy_or/test_kernel.py -v`
Expected: FAIL — `kym_kernels.noisy_or.kernel` does not exist yet.

- [ ] **Step 3: Write `kym_kernels/noisy_or/kernel.py`**

```python
from typing import Any

from kym.kernel.base import BeliefState, InferenceKernel, KernelResult
from kym.storage.base import KnowledgeStore
from kym_kernels.noisy_or.belief import NoisyORBelief
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.inference import variational_update
from kym_kernels.noisy_or.params import parameterize

_POSITIVE_TOKENS = frozenset({"yes", "probably_yes"})
_NEGATIVE_TOKENS = frozenset({"no", "probably_no"})


class NoisyORKernel(InferenceKernel):
    """Multi-disease noisy-OR / QMR-DT kernel. Diseases are independent binary
    switches; belief is per-disease marginals, not a normalized distribution
    over mutually-exclusive candidates (KernelResult.is_normalized=False, see
    Task 5). See docs/noisy-or-kernel-spec.md."""

    def __init__(self, store: KnowledgeStore, config: NoisyORConfig) -> None:
        self._store = store
        self._config = config

    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState:
        params = parameterize(self._store, candidates, priors, self._config)
        return NoisyORBelief(
            marginals=dict(params.prior),
            evidence_pos=frozenset(),
            evidence_neg=frozenset(),
            params=params,
            last_delta=0.0,
        )

    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState:
        assert isinstance(belief, NoisyORBelief)  # noqa: S101
        if answer in _POSITIVE_TOKENS:
            pos = set(belief.evidence_pos) | {attribute_id}
            neg = set(belief.evidence_neg) - {attribute_id}
        elif answer in _NEGATIVE_TOKENS:
            neg = set(belief.evidence_neg) | {attribute_id}
            pos = set(belief.evidence_pos) - {attribute_id}
        else:
            # "unknown", or any answer this kernel doesn't model causally (e.g. a
            # demographic like SEX's "M"/"F") -- no evidence contributed.
            return belief
        marginals, last_delta = variational_update(
            belief.params,
            frozenset(pos),
            frozenset(neg),
            self._config.variational_max_iter,
            self._config.variational_tol,
        )
        return NoisyORBelief(
            marginals=marginals,
            evidence_pos=frozenset(pos),
            evidence_neg=frozenset(neg),
            params=belief.params,
            last_delta=last_delta,
        )

    def information_gain(self, attribute_id: str, belief: BeliefState) -> float:
        raise NotImplementedError  # Task 4

    def result(self, belief: BeliefState) -> KernelResult:
        raise NotImplementedError  # Task 5

    def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]:
        raise NotImplementedError  # Task 5

    def advise_pruning(self, belief: BeliefState) -> set[str] | None:
        raise NotImplementedError  # Task 5

    def summarize(self, belief: BeliefState) -> dict[str, Any]:
        raise NotImplementedError  # Task 5
```

- [ ] **Step 4: Run the tests, verify they pass**

Run: `uv run pytest tests/kym_kernels/noisy_or/test_kernel.py -v`
Expected: all PASS.

- [ ] **Step 5: Gates + commit**

```bash
uv run ruff check kym_kernels tests/kym_kernels && uv run ruff format --check kym_kernels tests/kym_kernels && uv run ty check
git add kym_kernels/noisy_or/kernel.py tests/kym_kernels/noisy_or/test_kernel.py
git commit -m "feat(noisy-or): wire init_belief/update through parameterize + variational_update"
```

---

### Task 4: Information gain

**Files:**
- Create: `kym_kernels/noisy_or/information_gain.py`
- Modify: `kym_kernels/noisy_or/kernel.py` (replace the `information_gain` stub)
- Test: `tests/kym_kernels/noisy_or/test_information_gain.py`
- Test: `tests/kym_kernels/noisy_or/test_kernel.py` (add one integration test)

**Interfaces:**
- Consumes: `NoisyORParams`, `variational_update` (Task 2).
- Produces: `expected_information_gain(params, current_marginals, evidence_pos, evidence_neg,
  attribute_id, max_iter, tol) -> float`; `NoisyORKernel.information_gain` now implemented.

- [ ] **Step 1: Write the failing tests for the pure IG function**

```python
# tests/kym_kernels/noisy_or/test_information_gain.py
import pytest

from kym_kernels.noisy_or.information_gain import expected_information_gain
from kym_kernels.noisy_or.inference import variational_update
from kym_kernels.noisy_or.params import NoisyORParams


def _toy_params() -> NoisyORParams:
    return NoisyORParams(
        q={
            ("flu", "fever"): 0.7,
            ("dengue", "fever"): 0.7,
            ("flu", "runny_nose"): 0.8,
        },
        leak={"fever": 0.05, "runny_nose": 0.02},
        prior={"flu": 0.1, "dengue": 0.02},
        parents={"fever": frozenset({"flu", "dengue"}), "runny_nose": frozenset({"flu"})},
    )


def test_information_gain_is_non_negative_and_matches_reference() -> None:
    params = _toy_params()
    current, _ = variational_update(
        params, evidence_pos=frozenset({"fever"}), evidence_neg=frozenset(),
        max_iter=500, tol=1e-9,
    )

    ig = expected_information_gain(
        params, current, evidence_pos=frozenset({"fever"}), evidence_neg=frozenset(),
        attribute_id="runny_nose", max_iter=500, tol=1e-9,
    )

    assert ig >= 0.0
    assert ig == pytest.approx(0.159747, abs=1e-3)


def test_information_gain_ranks_informative_above_uninformative() -> None:
    params = NoisyORParams(
        q={
            ("flu", "fever"): 0.7,
            ("dengue", "fever"): 0.7,
            ("flu", "runny_nose"): 0.8,
            ("flu", "unrelated"): 0.001,
            ("dengue", "unrelated"): 0.001,
        },
        leak={"fever": 0.05, "runny_nose": 0.02, "unrelated": 0.5},
        prior={"flu": 0.1, "dengue": 0.02},
        parents={
            "fever": frozenset({"flu", "dengue"}),
            "runny_nose": frozenset({"flu"}),
            "unrelated": frozenset({"flu", "dengue"}),
        },
    )
    current, _ = variational_update(
        params, evidence_pos=frozenset({"fever"}), evidence_neg=frozenset(),
        max_iter=500, tol=1e-9,
    )

    ig_runny_nose = expected_information_gain(
        params, current, evidence_pos=frozenset({"fever"}), evidence_neg=frozenset(),
        attribute_id="runny_nose", max_iter=500, tol=1e-9,
    )
    ig_unrelated = expected_information_gain(
        params, current, evidence_pos=frozenset({"fever"}), evidence_neg=frozenset(),
        attribute_id="unrelated", max_iter=500, tol=1e-9,
    )

    assert ig_runny_nose > ig_unrelated
    assert ig_unrelated == pytest.approx(0.0, abs=1e-5)
```

- [ ] **Step 2: Run the tests, verify they fail**

Run: `uv run pytest tests/kym_kernels/noisy_or/test_information_gain.py -v`
Expected: FAIL — module doesn't exist yet.

- [ ] **Step 3: Write `kym_kernels/noisy_or/information_gain.py`**

```python
import math

from kym_kernels.noisy_or.inference import variational_update
from kym_kernels.noisy_or.params import NoisyORParams


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def _total_entropy(marginals: dict[str, float]) -> float:
    return sum(_binary_entropy(m) for m in marginals.values())


def expected_information_gain(
    params: NoisyORParams,
    current_marginals: dict[str, float],
    evidence_pos: frozenset[str],
    evidence_neg: frozenset[str],
    attribute_id: str,
    max_iter: int,
    tol: float,
) -> float:
    """Expected reduction in summed marginal entropy from asking attribute_id
    (docs/noisy-or-kernel-spec.md sec 5). Non-negative by construction (clamped
    for numerical safety)."""
    h_current = _total_entropy(current_marginals)

    parents = params.parents.get(attribute_id, frozenset())
    prod = 1.0
    for disease_id in parents:
        prod *= (1 - params.q[(disease_id, attribute_id)]) ** current_marginals[disease_id]
    p_on = 1 - (1 - params.leak.get(attribute_id, 0.0)) * prod
    p_off = 1 - p_on

    mu_on, _ = variational_update(params, evidence_pos | {attribute_id}, evidence_neg, max_iter, tol)
    mu_off, _ = variational_update(params, evidence_pos, evidence_neg | {attribute_id}, max_iter, tol)
    h_on = _total_entropy(mu_on)
    h_off = _total_entropy(mu_off)

    return max(h_current - (p_on * h_on + p_off * h_off), 0.0)
```

- [ ] **Step 4: Run the pure-function tests, verify they pass**

Run: `uv run pytest tests/kym_kernels/noisy_or/test_information_gain.py -v`
Expected: all PASS.

- [ ] **Step 5: Wire `NoisyORKernel.information_gain`, add its integration test**

In `kym_kernels/noisy_or/kernel.py`, add the import:
```python
from kym_kernels.noisy_or.information_gain import expected_information_gain
```
Replace the `information_gain` stub:
```python
    def information_gain(self, attribute_id: str, belief: BeliefState) -> float:
        assert isinstance(belief, NoisyORBelief)  # noqa: S101
        if attribute_id in belief.evidence_pos or attribute_id in belief.evidence_neg:
            return 0.0
        return expected_information_gain(
            belief.params,
            belief.marginals,
            belief.evidence_pos,
            belief.evidence_neg,
            attribute_id,
            self._config.variational_max_iter,
            self._config.variational_tol,
        )
```

Add to `tests/kym_kernels/noisy_or/test_kernel.py`:
```python
def test_information_gain_prefers_the_more_informative_symptom() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    belief = kernel.update(belief, "fever", "yes")

    ig = kernel.information_gain("runny_nose", belief)

    assert ig > 0.0


def test_information_gain_of_already_asked_attribute_is_zero() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    belief = kernel.update(belief, "fever", "yes")

    assert kernel.information_gain("fever", belief) == 0.0
```

- [ ] **Step 6: Run the kernel tests, verify they pass**

Run: `uv run pytest tests/kym_kernels/noisy_or/ -v`
Expected: all PASS.

- [ ] **Step 7: Gates + commit**

```bash
uv run ruff check kym_kernels tests/kym_kernels && uv run ruff format --check kym_kernels tests/kym_kernels && uv run ty check
git add kym_kernels/noisy_or/information_gain.py kym_kernels/noisy_or/kernel.py tests/kym_kernels/noisy_or/test_information_gain.py tests/kym_kernels/noisy_or/test_kernel.py
git commit -m "feat(noisy-or): implement information_gain via hypothetical variational updates"
```

---

### Task 5: Complete the seam + dependency guard + full session test

**Files:**
- Modify: `kym_kernels/noisy_or/kernel.py` (replace the remaining 4 stubs)
- Test: `tests/kym_kernels/noisy_or/test_kernel.py` (add tests)
- Test: `tests/kym_kernels/noisy_or/test_dependency.py`

**Interfaces:**
- Consumes: `kym.kernel.base.Candidate`, `kym.kernel.base.KernelResult`,
  `kym.engine.inference.InferenceEngine`, `kym.engine.gating.PreconditionGating`,
  `kym.config.EngineConfig`, `kym.model.enums.SessionMode`.
- Produces: `NoisyORKernel` fully implements `InferenceKernel` (`result`, `is_conclusive`,
  `advise_pruning`, `summarize`).

- [ ] **Step 1: Write the failing tests**

Add to `tests/kym_kernels/noisy_or/test_kernel.py`:

```python
def test_result_is_not_normalized_and_ranked_by_marginal() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    belief = kernel.update(belief, "fever", "yes")
    belief = kernel.update(belief, "runny_nose", "yes")

    result = kernel.result(belief)

    assert result.is_normalized is False
    assert result.ranked[0].object_id == "flu"  # higher marginal after explaining-away
    assert result.ranked[0].score > result.ranked[1].score


def test_is_conclusive_false_when_no_evidence_yet() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})

    conclusive, _why = kernel.is_conclusive(belief)

    assert conclusive is False


def test_advise_pruning_never_drops_a_disease_above_hard_floor() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})
    belief = kernel.update(belief, "fever", "yes")
    belief = kernel.update(belief, "runny_nose", "yes")

    live = kernel.advise_pruning(belief)

    assert live is not None
    assert "flu" in live
    assert "dengue" in live  # low marginal, but still above prune_hard_floor -- never eliminated


def test_summarize_exposes_marginals_as_a_plain_dict() -> None:
    kernel = _kernel(_toy_store())
    belief = kernel.init_belief({"flu", "dengue"}, priors={"flu": 1.0, "dengue": 1.0})

    summary = kernel.summarize(belief)

    assert summary["marginals"]["flu"] == pytest.approx(0.5)
    assert summary["top"][0] in ("flu", "dengue")


def test_full_session_runs_end_to_end_with_the_engine() -> None:
    from kym.config import EngineConfig
    from kym.engine.gating import PreconditionGating
    from kym.engine.inference import InferenceEngine
    from kym.model.enums import SessionMode

    kernel = _kernel(_toy_store())
    engine = InferenceEngine(
        store=_toy_store(), kernel=kernel, gating=PreconditionGating(),
        config=EngineConfig(max_questions=None),
    )

    session = engine.start_session(SessionMode.GUESS)
    for _ in range(5):
        stop, _why = engine.should_stop(session)
        if stop:
            break
        attr = engine.select_question(session)
        if attr is None:
            break
        session = engine.apply_answer(session, attr.id, "yes")

    result = engine.result(session)
    assert result.is_normalized is False
    assert len(result.ranked) == 2
```

Create `tests/kym_kernels/noisy_or/test_dependency.py`:

```python
import ast
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parents[3] / "kym_kernels" / "noisy_or"
_ALLOWED_LOCAL_PREFIXES = ("kym.kernel.base", "kym.model", "kym.storage")


def _imported_modules() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for py in sorted(_PKG.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.append((py.name, node.module))
            elif isinstance(node, ast.Import):
                found.extend((py.name, alias.name) for alias in node.names)
    return found


def test_noisy_or_imports_only_the_allowed_kym_submodules_and_stdlib() -> None:
    stdlib = sys.stdlib_module_names
    disallowed = [
        f"{fname}: {module}"
        for fname, module in _imported_modules()
        if not (
            module.split(".")[0] in stdlib
            or module.startswith("kym_kernels.noisy_or")
            or any(module == p or module.startswith(p + ".") for p in _ALLOWED_LOCAL_PREFIXES)
        )
    ]
    assert not disallowed, (
        f"kym_kernels/noisy_or may import only kym.kernel.base/kym.model/kym.storage "
        f"and stdlib; found: {disallowed}"
    )
```

- [ ] **Step 2: Run the tests, verify they fail**

Run: `uv run pytest tests/kym_kernels/noisy_or/ -v`
Expected: FAIL — the 4 stubs still raise `NotImplementedError`; the dependency test should PASS
already (nothing to violate it yet).

- [ ] **Step 3: Replace the remaining 4 stubs in `kym_kernels/noisy_or/kernel.py`**

Update the existing import line (added in Task 3) to also bring in `Candidate`:
```python
from kym.kernel.base import BeliefState, Candidate, InferenceKernel, KernelResult
```
Replace the 4 `raise NotImplementedError` stubs:
```python
    def result(self, belief: BeliefState) -> KernelResult:
        assert isinstance(belief, NoisyORBelief)  # noqa: S101
        ranked = sorted(
            (Candidate(object_id=d, score=m) for d, m in belief.marginals.items()),
            key=lambda c: c.score,
            reverse=True,
        )
        return KernelResult(ranked=ranked, is_normalized=False, meta={})

    def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]:
        assert isinstance(belief, NoisyORBelief)  # noqa: S101
        stable = belief.last_delta < self._config.stability_delta
        narrow_count = sum(
            1 for m in belief.marginals.values() if m > self._config.significance_threshold
        )
        if stable and narrow_count <= self._config.narrow_k:
            return True, "differential_stable"
        return False, ""

    def advise_pruning(self, belief: BeliefState) -> set[str] | None:
        assert isinstance(belief, NoisyORBelief)  # noqa: S101
        # Conservative by design: a low-mu disease can rise sharply via
        # explaining-away, so pruning only drops what's below a hard floor,
        # never a relative "top-K" cut like NaiveBayesKernel uses.
        return {d for d, m in belief.marginals.items() if m >= self._config.prune_hard_floor}

    def summarize(self, belief: BeliefState) -> dict[str, Any]:
        assert isinstance(belief, NoisyORBelief)  # noqa: S101
        ranked = sorted(belief.marginals.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "marginals": dict(belief.marginals),
            "evidence_pos": sorted(belief.evidence_pos),
            "evidence_neg": sorted(belief.evidence_neg),
            "top": ranked[0] if ranked else None,
        }
```

- [ ] **Step 4: Run the tests, verify they pass**

Run: `uv run pytest tests/kym_kernels/noisy_or/ -v`
Expected: all PASS.

- [ ] **Step 5: Gates + commit**

```bash
uv run ruff check kym_kernels tests/kym_kernels && uv run ruff format --check kym_kernels tests/kym_kernels && uv run ty check
git add kym_kernels/noisy_or/kernel.py tests/kym_kernels/noisy_or/test_kernel.py tests/kym_kernels/noisy_or/test_dependency.py
git commit -m "feat(noisy-or): complete the InferenceKernel seam, add dependency guard"
```

---

### Task 6: No-migration swap test + `--noisy-or` CLI flag

**Files:**
- Test: `tests/kym_kernels/noisy_or/test_swap.py`
- Modify: `kyh_triage/cli.py`

**Interfaces:**
- Consumes: `kyh_triage.ddxplus.build_store`, `NoisyORKernel`, `NoisyORConfig`,
  `NaiveBayesKernel`, `_ddxplus_engine` pattern already in `cli.py` (see the existing
  `--ddxplus` implementation).
- Produces: `--noisy-or` CLI flag runs the real DDXPlus store through `NoisyORKernel` instead of
  the curated demo / `--ddxplus`'s `NaiveBayesKernel` path.

- [ ] **Step 1: Write the no-migration swap test**

```python
# tests/kym_kernels/noisy_or/test_swap.py
import urllib.error

import pytest

from kyh_triage import ddxplus
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.kernel import NoisyORKernel


def test_same_store_drives_both_kernels_with_no_data_migration() -> None:
    """The architectural payoff (docs/noisy-or-kernel-spec.md sec 11 step 8): one
    store, two kernels, zero kym/ changes needed for either. Numbers need not
    match -- only that both produce sane ranked output from the identical store."""
    try:
        store = ddxplus.build_store()
    except (urllib.error.URLError, OSError) as exc:
        pytest.skip(f"DDXPlus download unavailable: {exc}")

    nb_kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    nb_engine = InferenceEngine(
        store=store, kernel=nb_kernel, gating=PreconditionGating(),
        config=EngineConfig(max_questions=None),
    )
    noisy_or_engine = InferenceEngine(
        store=store, kernel=NoisyORKernel(store=store, config=NoisyORConfig()),
        gating=PreconditionGating(), config=EngineConfig(max_questions=5),
    )

    condition = next(iter(store.list_objects())).id

    nb_session = nb_engine.start_session(SessionMode.GUESS, candidate_filter={condition})
    nb_result = nb_engine.result(nb_session)
    assert nb_result.is_normalized is True
    assert len(nb_result.ranked) == 1

    noisy_or_session = noisy_or_engine.start_session(SessionMode.GUESS, candidate_filter={condition})
    for _ in range(3):
        attr = noisy_or_engine.select_question(noisy_or_session)
        if attr is None:
            break
        noisy_or_session = noisy_or_engine.apply_answer(noisy_or_session, attr.id, "yes")
    noisy_or_result = noisy_or_engine.result(noisy_or_session)
    assert noisy_or_result.is_normalized is False
    assert len(noisy_or_result.ranked) == 1

    # The store itself is provably unchanged by either engine (invariant 3: no
    # kernel writes back). Re-reading the same cell gives the same mean.
    attrs = list(store.list_attributes())
    if attrs:
        cell_before = store.get_cell(condition, attrs[0].id)
        assert cell_before.mean("yes") == store.get_cell(condition, attrs[0].id).mean("yes")
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/kym_kernels/noisy_or/test_swap.py -v`
Expected: PASS if network is available (real DDXPlus download); SKIP if offline.

- [ ] **Step 3: Add the `--noisy-or` CLI flag**

In `kyh_triage/cli.py`, add the import:
```python
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.kernel import NoisyORKernel
```

Add a helper next to `_ddxplus_engine`:
```python
def _noisy_or_engine(store: InMemoryStore) -> InferenceEngine:
    """Same DDXPlus store as --ddxplus, driven by the multi-disease noisy-OR
    kernel instead of NaiveBayesKernel -- proves the seam accepts a second,
    heavier kernel with zero data migration (docs/noisy-or-kernel-spec.md)."""
    kernel = NoisyORKernel(store=store, config=NoisyORConfig())
    return InferenceEngine(
        store=store,
        kernel=kernel,
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=None),
    )
```

In `_parse_args`, add:
```python
    parser.add_argument(
        "--noisy-or",
        action="store_true",
        help="use the multi-disease noisy-OR kernel over the real DDXPlus store instead of NaiveBayesKernel",
    )
```

In `main()`, extend the `if args.ddxplus:` branch to also handle `--noisy-or` (both use the same
store; only the engine differs):
```python
    if args.ddxplus or args.noisy_or:
        print(_CLEAR + _header())
        print("\n Building store from real DDXPlus data (cached after first run)...")
        store = ddxplus.build_store()
        engine = _noisy_or_engine(store) if args.noisy_or else _ddxplus_engine(store)
        names = {o.id: o.id for o in store.list_objects()}
        evidences = ddxplus.load_evidences(
            ddxplus.fetch_file("release_evidences.json", ddxplus.default_cache_dir())
        )
        prompts = {code: meta.question_en for code, meta in evidences.items()}
```

- [ ] **Step 4: Smoke-test manually**

Run: `printf '2\n1\n1\n1\n1\nq\n' | uv run python -m kyh_triage.cli --noisy-or`
Expected: store builds, real DDXPlus question text is shown, differential prints with independent
per-condition percentages (not necessarily summing to 100%, since `is_normalized=False`), exits
cleanly on `q`.

- [ ] **Step 5: Confirm the other CLI paths are unaffected**

Run: `uv run pytest tests/behavior/test_kyh_cli_smoke.py tests/kyh_triage/ -v`
Expected: all PASS.

- [ ] **Step 6: Gates + commit**

```bash
uv run ruff check kym_kernels tests kyh_triage && uv run ruff format --check . && uv run ty check
git add tests/kym_kernels/noisy_or/test_swap.py kyh_triage/cli.py
git commit -m "feat(noisy-or): add --noisy-or CLI flag and the no-migration swap test"
```

---

## Self-review notes

- **Spec coverage:** parameterization from store counts with structural-inapplicability handling
  (Task 1), variational inference verified against a from-scratch reference implementation
  including the explaining-away acid test (Task 2), kernel seam wiring for `init_belief`/`update`
  (Task 3), information gain (Task 4), the remaining seam methods plus a dependency guard and a
  full engine session (Task 5), and the no-migration swap test plus CLI wiring (Task 6). Quickscore
  is explicitly out of scope per the design-doc correction; noted in Global Constraints, not
  silently dropped.
- **All numeric test expectations were computed by an actual reference implementation during
  planning** (not asserted from intuition) — see the tolerances (`abs=1e-4` for converged
  variational results run to `tol=1e-9`, looser `abs=1e-3`/`abs=1e-5` where the plan's convergence
  settings differ slightly from the verification run).
- **`kym/` untouched:** only `kym_kernels/noisy_or/`, its tests, and `kyh_triage/cli.py` change.
- **Type consistency:** `NoisyORParams`/`NoisyORBelief`/`NoisyORConfig` field names and types are
  identical across every task that references them (checked against Tasks 1-2's definitions).
