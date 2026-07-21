# kym — Architecture (Core, Phase 1)

Scope: the reusable core `kym` plus its default `NaiveBayesKernel`. Heavy kernels, domains,
safety, data pipelines, and the agent layer are **out of scope** here (Phase 2 — see
`roadmap.md`). The core must stay domain- and (beyond the seam) kernel-agnostic.

---

## 1. Module map

```mermaid
flowchart LR
  subgraph model["kym/model"]
    OBJ[Object]; ATTR[Attribute]; CELL[Cell]; PRI[Prior]; PROV[Provenance]; ENUM[enums]; PRED[Predicate]
  end
  subgraph storage["kym/storage"]
    KS[KnowledgeStore]; MEM[InMemoryStore]
  end
  subgraph kernel["kym/kernel"]
    BASE["base: InferenceKernel · BeliefState · KernelResult"]
    LIK["likelihood: LikelihoodModel"]
    NB["naive_bayes: NaiveBayesKernel (default)"]
  end
  subgraph engine["kym/engine"]
    SESS[Session]; IE[InferenceEngine]; GATE[GatingPolicy]
  end
  subgraph learning["kym/learning"]
    LRN[Learner]; POL[LearningPolicy]; AMB[AmbiguityDetector]
  end
  subgraph debug["kym/debug"]
    DBG[Debugger]
  end
  model --> storage
  storage --> engine
  kernel --> engine
  storage --> learning
  engine --> debug
  storage --> kernel
```

Dependency rule (enforced): `engine`/`learning`/`debug` may depend on `model`, `storage`,
`kernel/base`. Nothing in the core depends on a specific *domain* or on kernels other than the
default. `kernel/base` depends only on `model`.

---

## 2. Data model (`kym/model`)

```python
class Object:      id: str; labels: dict[str, str]; prior_weight: float = 1.0
class AttributeKind(Enum): OBJECTIVE; EXPERIENTIAL          # controls the forgetting factor γ
class Attribute:   id: str; value_space: list[str]          # includes "not_applicable"
                   kind: AttributeKind; precondition: Predicate | None; gamma: float
class Cell:        value_space: list[str]                   # bound at read time (§3); lets mean be well-defined when empty
                   counts: dict[str, float]                 # OBSERVED evidence only; may be empty / all-zero
                   provenance: list[Provenance]
                   def mean(value: str) -> float            # SMOOTHED: (counts[value] + α) / (N + α·|value_space|)
                                                             #   α = PRIOR_ALPHA (§11). Empty counts ⇒ uniform 1/|V|, never 0.
                   def confidence() -> float                # N = sum(counts)  — observed mass only; excludes the α prior
                   def state() -> CellState                 # OBSERVED | NOT_APPLICABLE | UNOBSERVED
class Provenance:  source: str; value: str; weight: float; obs_id: str | None; ts: float
class Prior:       object_id: str; weight: float; strata: dict | None
class CellState(Enum): OBSERVED; NOT_APPLICABLE; UNOBSERVED
class Predicate:   # declarative, serializable gating condition over the answer history
                   clauses: list[tuple[str, set[str]]]      # AND of (attribute_id, allowed answer values)
                   def evaluate(self, answers: Mapping[str, str]) -> bool
                   #   True iff every clause's attribute was answered with a value in its allowed set.
                   #   Empty clauses ⇒ always eligible. Declarative (data, not a lambda) so it
                   #   round-trips through seed.json / storage.
```

Three cell states, all derived from one count vector:

| State | Shape | Meaning |
|---|---|---|
| `UNOBSERVED` | flat, low total (≈ prior) | applies but not learned → floats neutrally |
| `OBSERVED` | mass on real values | learned → contributes signal |
| `NOT_APPLICABLE` | mass on `not_applicable` | structurally doesn't apply |

Rules: absence of data ⇒ `UNOBSERVED` (never "no"); `NOT_APPLICABLE` requires positive evidence
or is derived from a gating precondition.

**Smoothed mean — why `mean` is never 0 (this is what prevents hard elimination at its root).**
`mean` is a Dirichlet posterior mean with a symmetric prior `α = PRIOR_ALPHA > 0` (default `1.0`,
Laplace): `mean(v) = (counts[v] + α) / (N + α·|V|)`, where `N = Σ_v counts[v]` and `V = value_space`.
Consequences, each of which removes a failure mode:

- `Σ_v mean(v) = 1` for **every** cell → IG's `P[v]` stays a proper distribution.
- `mean(v) > 0` **always** (α > 0) → no object can be driven to evidence 0. No-hard-elimination is
  *structural*, not a floor bolted on afterward.
- `N = 0` (never observed) ⇒ `mean(v) = 1/|V|` — **uniform** ("could be anything"), not zero
  ("impossible"). This is the whole point: ignorance is maximum entropy, not elimination.
- `N → ∞` ⇒ `mean(v) → counts[v]/N`. Smoothing vanishes with evidence, so heavy seeds are
  essentially untouched: `{yes:47, no:3}` with `|V|=3` gives `mean(yes) = 48/53 ≈ 0.906`.

Because an unobserved cell must not be `0/0`, `mean` needs `|V|`; the store therefore binds
`value_space` into every cell it returns, including the synthesized ignorance cell (§3).

**Modeling guideline — keep `value_space` tight.** Include `"not_applicable"` **only when N/A is a
real possibility** (a gateable attribute like `broth_spicy`). Otherwise the uniform prior wastes
`1/|V|` of an unobserved cell's mass on an impossible outcome — a pure binary attribute (food's
`cay`) should be `{yes, no}` with `|V|=2`, not `{yes, no, not_applicable}`.

---

## 3. Storage (`kym/storage`)

```python
class KnowledgeStore(ABC):
    def get_object(id) -> Object
    def list_objects() -> Iterable[Object]
    def get_attribute(id) -> Attribute
    def list_attributes() -> Iterable[Attribute]
    def get_cell(object_id, attribute_id) -> Cell        # NEVER None; absent ⇒ uniform ignorance cell (§2)
    def put_cell(object_id, attribute_id, cell) -> None   # materialize on write
    def cells_for_attribute(attribute_id) -> Iterable[tuple[str, Cell]]
    def get_priors() -> dict[str, Prior]
    def bulk_put(cells: Iterable[tuple[str, str, Cell]]) -> None  # raw restore of materialized cells (snapshot reload)
```

- **Stores raw counts, not parameterizations.** Kernels parameterize on read. This is what makes
  a kernel swap free of data migration.
- **Sparse storage, dense semantics:** only cells deviating from the prior are materialized;
  `get_cell` synthesizes an ignorance cell (empty `counts`, `value_space` bound from the attribute)
  for anything absent and never returns `None`. Its `mean` is uniform `1/|V|`, not zero (§2).
- Phase 1 backend: `InMemoryStore`. A `SQLiteStore` is a later add behind the same interface.

---

## 4. The kernel seam (`kym/kernel`)

The single most important boundary in the system.

```python
# kym/kernel/base.py
class BeliefState(ABC):
    """Opaque to the engine. Only the owning kernel interprets its contents."""

@dataclass(frozen=True)
class Candidate:      object_id: str; score: float          # semantics are kernel-defined
@dataclass(frozen=True)
class KernelResult:   ranked: list[Candidate]; is_normalized: bool; meta: dict

class InferenceKernel(ABC):
    # The whole contract is the methods the engine actually calls, over an opaque BeliefState.
    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState
    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState
    def information_gain(self, attribute_id: str, belief: BeliefState) -> float
    def result(self, belief: BeliefState) -> KernelResult
    def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]   # belief-based stop ONLY (not exhaustion)
    def advise_pruning(self, belief: BeliefState) -> set[str] | None
    def summarize(self, belief: BeliefState) -> dict                   # debug-facing: opaque belief → plain dict
```

> **No `parameterize` / `KernelParams` on the seam.** Turning stored counts into whatever a kernel's
> math needs is an *internal* per-kernel step whose output never leaves the kernel — the engine
> calls only `init_belief` / `update` / `information_gain` / `result` / `is_conclusive` /
> `advise_pruning` (and `debug/` calls `summarize`). There is therefore no shared params type to
> define. Each kernel
> parameterizes privately (typically inside `init_belief`, once over the candidate set): the default
> NB kernel reads `cell.mean(value)` directly and needs no params type at all; a heavier kernel
> (Phase 2 noisy-OR) defines its own concrete `NoisyORParams`. This keeps invariant §8.3
> ("store counts, not parameterizations") a *property* of each kernel rather than a frozen signature.

### 4.1 Default kernel — `NaiveBayesKernel` (in-core)

Lives in `kym/kernel/naive_bayes.py`. It is lightweight (no heavy dependencies), so it ships
*inside* the core and makes the core independently runnable and testable.

```python
class NaiveBayesKernel(InferenceKernel):
    # (internal) params: none — reads cell.mean(value) directly via a soft LikelihoodModel
    #                     (match/mismatch/hedge/unknown/N-A)
    # init_belief:    normalized dict over candidates from priors (prior_weight × prevalence)
    # update:         posterior(o) ∝ belief(o) · Σ_v mean(o,v)·likelihood(v, answer)  → renormalize
    # information_gain: IG = H(belief) − Σ_v P[v]·H(belief|v), outer sum over attribute.VALUE_SPACE
    #                   (incl. "not_applicable"), NOT the response scale. P[v]=Σ_o belief(o)·mean(o,v)
    #                   (auto-normalized); skip v with P[v]=0. See note below.
    # result:         KernelResult(ranked=sorted desc, is_normalized=True)
    # is_conclusive:  top > confidence_threshold   (belief-based only; exhaustion is the engine's job, §5)
    # advise_pruning: keep objects with belief ≥ prune_floor · max(belief)   (safe: mutually exclusive)
    # summarize:      {"ranked": [(object_id, prob), …], "top": (object_id, prob)}
    #
    # ctor: NaiveBayesKernel(store: KnowledgeStore, likelihood: LikelihoodModel, config: NaiveBayesConfig)
    #       — see §11. `store` is required: every method that reads mean(o,v) needs it, and no
    #       InferenceKernel method signature carries a store or cell, so the kernel must hold one.
    #       confidence_threshold / prune_floor / prior_floor are the KERNEL's config, not the engine's.
```

> Heavier kernels (noisy-OR / QMR-DT) are **Phase 2** and live in a separate `kym_kernels/`
> package so their cost and assumptions never enter the core.

> **IG alphabet (why value_space, not the response scale).** `information_gain` marginalizes over
> the attribute's `value_space` — the object's *true* values — using `P[v] = Σ_o belief(o)·mean(o,v)`,
> which is automatically a valid distribution (`mean` sums to 1 over `value_space`). It does **not**
> marginalize over the graded `SoftLikelihood` scale, for three reasons: (1) selection wants how the
> attribute's *value* partitions candidates — world structure — whereas the graded scale is
> *reporting noise* that belongs in `update`; (2) the raw `SoftLikelihood` is unnormalized per value
> (`L(v,"unknown")=1.0 ∀v`), so feeding it into the outer sum would make `Σ P ≠ 1` and break the
> formula; (3) it wouldn't change the argmax anyway — `P("unknown")` is a value-independent constant
> identical across attributes. Consequence, stated plainly: **IG ranges over `value_space` (faithful);
> `update` ranges over the response scale (soft).** Same `mean(o,v)` cells, two alphabets, two
> questions ("value of asking" vs "trust in the answer received") — no inconsistency.

---

## 5. Engine (`kym/engine`) — kernel-agnostic orchestration

```python
class SessionMode(Enum): GUESS; RECOMMEND; LEARN

class Session:
    mode: SessionMode
    belief: BeliefState               # OPAQUE — never inspected by the engine
    answers: dict[str, str]           # attribute_id -> answer   (drives gating)
    asked: set[str]
    live: set[str]                    # updated from kernel.advise_pruning

class InferenceEngine:
    def __init__(self, store, kernel: InferenceKernel, gating: GatingPolicy, config: EngineConfig)
    def start_session(self, mode: SessionMode, candidate_filter: set[str] | None = None) -> Session
    def eligible_attributes(self, s) -> list[Attribute]       # gating on answer history only
    def select_question(self, s) -> Attribute | None          # argmax kernel.information_gain
    def apply_answer(self, s, attribute_id, answer) -> Session
        # record answer/asked → belief = kernel.update(...) → live = kernel.advise_pruning(...) or live
    def should_stop(self, s) -> tuple[bool, str]
        # AUTHORITY over ending. Composes three independently-owned conditions:
        #   ok, why = kernel.is_conclusive(s.belief)         # belief-based (kernel's data)
        #   if ok: return True, why                          # e.g. "confident" / "differential_stable"
        #   if not self.eligible_attributes(s): return True, "exhausted"   # gating (engine's data)
        #   if config.max_questions reached: return True, "max_questions" # engine's own turn cap
        #   return False, ""
    def result(self, s) -> KernelResult                       # delegates to kernel
```

- Holds **one** kernel, injected at construction. Swapping = constructing with a different kernel.
- **Gating** uses only `answers` (answer history) — kernel-agnostic — so it stays clean in the core.
- **Stopping is split by ownership.** The kernel's `is_conclusive` judges only the *belief* (its
  data); the engine's `should_stop` judges *ending* by OR-ing that verdict with **exhaustion**
  (`eligible_attributes` empty — the engine's data). The kernel never sees the attribute list, so
  the loop always tests `engine.should_stop`, never `kernel.is_conclusive` directly.

### 5.1 Session loop

```mermaid
flowchart TD
  A["start_session(mode)"] --> B["kernel.init_belief(candidates, priors)"]
  B --> C{"engine.should_stop?<br/>(kernel.is_conclusive OR exhausted)"}
  C -- yes --> R["kernel.result"]
  C -- no --> D["eligible_attributes (gating: answer history)"]
  D --> E["select_question = argmax kernel.information_gain"]
  E -- none --> R
  E --> F["[caller phrases + collects answer]"]
  F --> G["kernel.update(belief, attr, answer)"]
  G --> H["kernel.advise_pruning → live"]
  H --> C
  R --> S["record_session (learning)"]
```

---

## 6. Learning (`kym/learning`)

```python
class LearningPolicy:
    locked_sources: set[str] = set()                     # sources gameplay may not overwrite
    gameplay_writable_kinds: set[AttributeKind] | None   # None = all kinds writable

class Learner:
    def __init__(self, store, policy: LearningPolicy, config: LearnerConfig)
    def update_cell(self, object_id, attribute_id, value, weight, source, obs_id=None)
        # dedup(obs_id) → materialize-if-absent → forget(counts *= γ per kind) → add(weight)
        # → append provenance         (NO ε floor on counts — positivity is owned by α in mean(), §2)
        # POLICY GATE: gameplay writes to locked cells / non-writable kinds are skipped
    def record_session(self, session: Session, outcome: SessionOutcome)
    def retract_source(self, source)                     # subtract a source's contributions
    def seed(self, source: SeedSource, default_weight: float = 1.0)   # bulk ingest — see §10

class AmbiguityDetector:
    def detect(self, attribute_id) -> list[str]          # high-count bimodal ⇒ reword question
```

- **Additive, never overwrite.** Blending sources = adding counts. A moving average is the
  γ special case; γ is per attribute-kind (`OBJECTIVE` → γ = 1, no forgetting).
- **Provenance is mandatory** on every write (enables audit + `retract_source`).
- **No count floor.** Stored `counts` are pure observed evidence and may be 0; positivity (and thus
  no-hard-elimination) is owned by the prior `α > 0` inside `mean` (§2), not by a floor on counts.
  One mechanism, at the level where elimination actually happens (the mean), not two.
- The `LearningPolicy` **lock hook** exists in the core but ships empty; domains (Phase 2)
  configure it (e.g. medical clinical-cell lock).

```mermaid
flowchart TD
  A["signal (value, weight, source, obs_id)"] --> B{"dedup: obs_id seen?"}
  B -- yes --> Z["skip"]
  B -- no --> C{"policy gate: gameplay to locked/non-writable?"}
  C -- blocked --> Z2["skip"]
  C -- allowed --> D["materialize if absent"]
  D --> E["counts *= γ (per kind)"]
  E --> F["counts[value] += weight"]
  F --> H["append provenance"]
```

---

## 7. Debug (`kym/debug`)

```python
class Debugger:
    def explain_cell(object_id, attribute_id) -> dict        # counts, mean, confidence, state, provenance
    def explain_question_choice(session) -> list[dict]       # [{attribute, ig}] via kernel.information_gain
    def explain_result(session) -> dict                      # kernel.result + evidence trace
    def snapshot(session) -> dict                            # serializable (belief summarized via kernel hook)
```

Emits structured data only; rendering is a caller concern. The kernel provides a summarization
hook so `snapshot` can serialize an opaque `BeliefState` without the debugger reading its internals.

---

## 8. Invariants (non-negotiable)

1. **BeliefState opacity.** The engine/learning/debug never read inside a `BeliefState`; they only
   pass it back to the kernel (debug obtains a plain dict via `kernel.summarize`). (Test/lint
   asserts zero such reads.)
2. **Dependency direction.** apps → kernels → core. The core imports no kernel except the in-core
   default, and no domain. Ever.
3. **Store counts, not parameterizations.** Persistence holds raw counts; each kernel interprets
   them internally on read (no shared params type on the seam). Guarantees migration-free swaps.
4. **Never hard-eliminate.** `mean` is Dirichlet-smoothed with `α > 0` (§2), so every value has
   positive mass and every object positive evidence — no answer can zero out a candidate, and a
   wrong answer stays recoverable. Structural, not a floor bolted on.
5. **Prior-on-read.** `get_cell` never returns `None`; absence = ignorance prior.
6. **Provenance always.** No count is written without a source tag.

---

## 9. Folder structure (Phase 1)

```
repo/
├── kym/
│   ├── model/      object.py attribute.py cell.py prior.py provenance.py enums.py predicate.py
│   ├── storage/    base.py memory.py seed.py
│   ├── kernel/     base.py naive_bayes.py likelihood.py      # default kernel is in-core
│   ├── engine/     inference.py session.py gating.py
│   ├── learning/   learner.py policy.py ambiguity.py
│   ├── debug/      debugger.py snapshot.py
│   ├── config.py   types.py  __init__.py
├── tests/          model/ storage/ kernel/ engine/ learning/ debug/
├── pyproject.toml
├── overview.md  architecture.md  roadmap.md  CLAUDE.md
└── scripts/        toy_seed.py      # small in-memory dataset for tests/demos
```

Phase 2 will add sibling packages (`kym_kernels/noisy_or/`, `kyh_triage/`, `web/`) without
modifying `kym/`. If that ever requires a core change, the seam was wrong — fix the seam, not the
core's openness.

---

## 10. `SeedSource` (dataset ingestion)

`SeedSource` is the bulk-ingestion abstraction for getting external data (DDXPlus, HPO,
GBD-VN, a hand-curated CSV) into the store. The insight that keeps it consistent with everything
else: **seeding is just bulk learning.** A `SeedSource` yields provenance-tagged count additions;
`Learner.seed` applies them through the same `update_cell` path, so seeding inherits dedup, the
γ forgetting rule, provenance logging, and the lock policy for free (no floor ε — positivity is
owned by `α` in `Cell.mean`, §2).

```python
# kym/storage/seed.py
@dataclass(frozen=True)
class SeedRecord:
    object_id: str
    attribute_id: str
    value: str                     # must be in the attribute's value_space (incl. "not_applicable")
    weight: float | None = None    # per-record pseudo-count; None ⇒ caller's default_weight
    obs_id: str | None = None      # stable id for dedup / idempotent re-ingest

class SeedSource(ABC):
    @property
    @abstractmethod
    def source_tag(self) -> str: ...          # provenance label, e.g. "SEED:hpo" — the lock keys on this
    @abstractmethod
    def iter_records(self) -> Iterable[SeedRecord]: ...   # streamed, so large datasets don't load fully
```

### Contract

- **`iter_records` streams.** It must not require the whole dataset in memory (DDXPlus/HPO scale).
- **`source_tag` identifies the source**, not each record. It is what `LearningPolicy.locked_sources`
  checks, so the tag belongs to the source (a dataset knows what it is). Use `"SEED:<name>"`.
- **Records emit counts, never parameterizations** (invariant §8.3). A value + a weight (pseudo-count)
  only. Converting domain "frequency" into counts is the source's job (see example).
- **Unobserved stays unobserved.** A source emits records only for cells it has evidence about;
  cells it says nothing about remain at the ignorance prior. To assert structural inapplicability,
  emit a record with `value="not_applicable"`.
- **Idempotent re-ingest.** Give each record a stable `obs_id` so re-running an import is a no-op
  (dedup in `update_cell`). Fixing a bad dataset later is `Learner.retract_source(source_tag)`
  followed by re-`seed`.

### Canonical path

```python
def Learner.seed(source: SeedSource, default_weight: float = 1.0) -> None:
    for r in source.iter_records():
        self.update_cell(
            r.object_id, r.attribute_id, r.value,
            weight=(r.weight if r.weight is not None else default_weight),
            source=source.source_tag,
            obs_id=r.obs_id,
        )
```

`KnowledgeStore.bulk_put` (§3) is a *different*, lower-level path: raw restore of already-materialized
cells for snapshot reload. Dataset ingestion always goes through `Learner.seed`, never `bulk_put`,
so it can never bypass provenance or the lock.

### Example — HPO frequency → counts

HPO gives a frequency per disease–phenotype (e.g. 0.94, or "3/56"). A `SeedSource` turns that into
pseudo-counts using a confidence scale `K` (how much a full annotation is "worth"):

```python
# frequency f for (disease, symptom), scale K (e.g. 50):
#   yes-count = round(f · K),  no-count = round((1 − f) · K)
# emit one record per non-zero value:
SeedRecord("dengue", "fever", "yes", weight=47, obs_id="hpo:dengue:fever")   # f≈0.94, K=50
SeedRecord("dengue", "fever", "no",  weight=3,  obs_id="hpo:dengue:fever:neg")
```

Higher `K` ⇒ a heavier, more confident seed (harder for gameplay to move) — exactly the objective
vs. experiential weighting discussed for the domain layers.

---

## 11. Config, policy & shared types

The remaining types referenced above, with their homes. Defining these completes the 1.2 freeze —
no signature in this document references an undefined name.

```python
# kym/model/enums.py
class AttributeKind(Enum): OBJECTIVE; EXPERIENTIAL          # (also shown in §2) controls γ
class CellState(Enum):     OBSERVED; NOT_APPLICABLE; UNOBSERVED    # (also §2)
class SessionMode(Enum):   GUESS; RECOMMEND; LEARN                 # (also §5)
class OutcomeStatus(Enum): CONFIRMED; CORRECTED; ACCEPTED; ABANDONED

# kym/types.py
@dataclass(frozen=True)
class SessionOutcome:
    status: OutcomeStatus
    actual_object_id: str | None = None     # required iff status == CORRECTED (the true answer)
    #   CONFIRMED  = guess correct        → learn onto the confirmed object
    #   CORRECTED  = guess wrong          → learn onto actual_object_id (create if new)
    #   ACCEPTED   = recommend chosen     → light-weight learn onto the choice
    #   ABANDONED  = user quit            → no learning

# kym/kernel/likelihood.py
class LikelihoodModel(ABC):
    def likelihood(self, stored_value: str, answer: str) -> float
    #   P(user says `answer` | object's true value is `stored_value`). Soft — never 0.

class SoftLikelihood(LikelihoodModel):        # the default
    #   answer alphabet, binary attrs:  yes · probably_yes · unknown · probably_no · no
    #   categorical attrs:              answer ∈ value_space, or "unknown"
    #   match → ~0.85 · mismatch → ~0.15 · hedges → between
    #   "unknown"                     → 1.0 for every stored_value (contributes no evidence)
    #   stored_value == "not_applicable" under a definite yes/no answer → strong mismatch

# kym/engine/gating.py
class GatingPolicy(ABC):
    def is_eligible(self, attribute: Attribute, answers: Mapping[str, str]) -> bool

class PreconditionGating(GatingPolicy):       # the default
    #   is_eligible = attribute.precondition is None or attribute.precondition.evaluate(answers)

# kym/config.py
PRIOR_ALPHA: float = 1.0                       # model-wide Dirichlet smoothing for Cell.mean (§2).
                                               # α > 0 ⇒ every mean is a positive distribution; this
                                               # is the single owner of no-hard-elimination (§8.4).

@dataclass(frozen=True)
class EngineConfig:
    max_questions: int | None = None          # hard cap on turns (None = unlimited)
    learn_injection_rate: float = 0.0         # ε: fraction of turns using LEARN scoring (0 = off)

@dataclass(frozen=True)
class LearnerConfig:
    pass                                       # no count floor — positivity is α's job (§2, §8.4).
                                               # Reserved for learner knobs (e.g. a count cap) in 1.5;
                                               # kept now only to freeze Learner.__init__'s signature.

@dataclass(frozen=True)
class NaiveBayesConfig:                        # kernel-owned config, NOT engine config
    confidence_threshold: float = 0.9         # is_conclusive: stop when top belief exceeds this
    prune_floor: float = 1e-4                 # advise_pruning: drop objects below floor · max
    prior_floor: float = 1e-6                 # init_belief: floor for missing/zero/negative priors
                                               #   (invariant §8.4 — a candidate must never start at 0)
```

Notes:
- `confidence_threshold` and `prune_floor` live with the **kernel**, not the engine — different
  kernels judge conclusiveness differently (noisy-OR uses differential stability, not a single
  top). The engine only knows `EngineConfig`.
- `Predicate` (§2) is declarative on purpose: gating conditions come from data (DDXPlus hierarchy,
  a domain's schema), so they must serialize. No lambdas in preconditions.
- `SoftLikelihood`'s "unknown ⇒ 1.0 everywhere" is what makes a *don't-know* answer contribute no
  evidence, and "N/A under a definite answer ⇒ strong mismatch" is what lets the N/A outcome keep
  the likelihood honest (invariant §8.4 stays intact — mismatch is small, never 0). Note this model
  is an **`update`-time** concern; `information_gain` does not use it (it marginalizes over
  `value_space` via `mean`, see §4.1).