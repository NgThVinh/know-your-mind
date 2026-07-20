# kym — Architecture (Core, Phase 1)

Scope: the reusable core `kym` plus its default `NaiveBayesKernel`. Heavy kernels, domains,
safety, data pipelines, and the agent layer are **out of scope** here (Phase 2 — see
`roadmap.md`). The core must stay domain- and (beyond the seam) kernel-agnostic.

---

## 1. Module map

```mermaid
flowchart LR
  subgraph model["kym/model"]
    OBJ[Object]; ATTR[Attribute]; CELL[Cell]; PRI[Prior]; PROV[Provenance]
  end
  subgraph storage["kym/storage"]
    KS[KnowledgeStore]; MEM[InMemoryStore]
  end
  subgraph kernel["kym/kernel"]
    BASE["base: InferenceKernel · BeliefState · KernelResult"]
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
class Cell:        counts: dict[str, float]; provenance: list[Provenance]
                   def mean(value: str) -> float            # counts[value] / total
                   def confidence() -> float                # sum(counts)
                   def state() -> CellState                 # OBSERVED | NOT_APPLICABLE | UNOBSERVED
class Provenance:  source: str; value: str; weight: float; obs_id: str | None; ts: float
class Prior:       object_id: str; weight: float; strata: dict | None
```

Three cell states, all derived from one count vector:

| State | Shape | Meaning |
|---|---|---|
| `UNOBSERVED` | flat, low total (≈ prior) | applies but not learned → floats neutrally |
| `OBSERVED` | mass on real values | learned → contributes signal |
| `NOT_APPLICABLE` | mass on `not_applicable` | structurally doesn't apply |

Rules: absence of data ⇒ `UNOBSERVED` (never "no"); `NOT_APPLICABLE` requires positive evidence
or is derived from a gating precondition.

---

## 3. Storage (`kym/storage`)

```python
class KnowledgeStore(ABC):
    def get_object(id) -> Object
    def list_objects() -> Iterable[Object]
    def get_attribute(id) -> Attribute
    def list_attributes() -> Iterable[Attribute]
    def get_cell(object_id, attribute_id) -> Cell        # NEVER None; absent ⇒ ignorance prior
    def put_cell(cell) -> None                            # materialize on write
    def cells_for_attribute(attribute_id) -> Iterable[tuple[str, Cell]]
    def get_priors() -> dict[str, Prior]
    def seed_from(source: SeedSource) -> None
```

- **Stores raw counts, not parameterizations.** Kernels parameterize on read. This is what makes
  a kernel swap free of data migration.
- **Sparse storage, dense semantics:** only cells deviating from the prior are materialized;
  `get_cell` synthesizes the prior for anything absent and never returns `None`.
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
    def parameterize(self, cell: Cell) -> KernelParams        # counts → params
    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState
    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState
    def information_gain(self, attribute_id: str, belief: BeliefState) -> float
    def result(self, belief: BeliefState) -> KernelResult
    def should_stop(self, belief: BeliefState) -> tuple[bool, str]
    def advise_pruning(self, belief: BeliefState) -> set[str] | None
```

### 4.1 Default kernel — `NaiveBayesKernel` (in-core)

Lives in `kym/kernel/naive_bayes.py`. It is lightweight (no heavy dependencies), so it ships
*inside* the core and makes the core independently runnable and testable.

```python
class NaiveBayesKernel(InferenceKernel):
    # parameterize:   cell.mean(value) via a soft LikelihoodModel (match/mismatch/hedge/unknown)
    # init_belief:    normalized dict over candidates from priors (prior_weight × prevalence)
    # update:         posterior(o) ∝ belief(o) · Σ_v mean(o,v)·likelihood(v, answer)  → renormalize
    # information_gain: expected entropy reduction over the object distribution (incl. N/A outcome)
    # result:         KernelResult(ranked=sorted desc, is_normalized=True)
    # should_stop:    top > threshold OR no eligible attributes
    # advise_pruning: keep objects with belief ≥ floor · max(belief)   (safe: mutually exclusive)
```

> Heavier kernels (noisy-OR / QMR-DT) are **Phase 2** and live in a separate `kym_kernels/`
> package so their cost and assumptions never enter the core.

---

## 5. Engine (`kym/engine`) — kernel-agnostic orchestration

```python
class Session:
    mode: SessionMode                 # GUESS | RECOMMEND | LEARN
    belief: BeliefState               # OPAQUE — never inspected by the engine
    answers: dict[str, str]           # attribute_id -> answer   (drives gating)
    asked: set[str]
    live: set[str]                    # updated from kernel.advise_pruning

class InferenceEngine:
    def __init__(self, store, kernel: InferenceKernel, gating: GatingPolicy, config)
    def start_session(self, mode, candidate_filter=None) -> Session
    def eligible_attributes(self, s) -> list[Attribute]       # gating on answer history only
    def select_question(self, s) -> Attribute | None          # argmax kernel.information_gain
    def apply_answer(self, s, attribute_id, answer) -> Session
        # record answer/asked → belief = kernel.update(...) → live = kernel.advise_pruning(...) or live
    def should_stop(self, s) -> tuple[bool, str]              # delegates to kernel
    def result(self, s) -> KernelResult                       # delegates to kernel
```

- Holds **one** kernel, injected at construction. Swapping = constructing with a different kernel.
- **Gating** uses only `answers` (answer history) — kernel-agnostic — so it stays clean in the core.

### 5.1 Session loop

```mermaid
flowchart TD
  A["start_session(mode)"] --> B["kernel.init_belief(candidates, priors)"]
  B --> C{"should_stop? (kernel)"}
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
    def __init__(self, store, policy: LearningPolicy, config)
    def update_cell(self, object_id, attribute_id, value, weight, source, obs_id=None)
        # dedup(obs_id) → materialize-if-absent → forget(counts *= γ per kind) → add(weight)
        # → floor(ε) → append provenance
        # POLICY GATE: gameplay writes to locked cells / non-writable kinds are skipped
    def record_session(self, session, outcome)
    def retract_source(self, source)                     # subtract a source's contributions
    def seed(self, seed_source, weight, source)          # bulk priors

class AmbiguityDetector:
    def detect(self, attribute_id) -> list[str]          # high-count bimodal ⇒ reword question
```

- **Additive, never overwrite.** Blending sources = adding counts. A moving average is the
  γ special case; γ is per attribute-kind (`OBJECTIVE` → γ = 1, no forgetting).
- **Provenance is mandatory** on every write (enables audit + `retract_source`).
- **Floor ε** keeps every value > 0 so no candidate is ever hard-eliminated.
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
  F --> G["floor ε"]
  G --> H["append provenance"]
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
   pass it back to the kernel. (Test/lint asserts zero such reads.)
2. **Dependency direction.** apps → kernels → core. The core imports no kernel except the in-core
   default, and no domain. Ever.
3. **Store counts, not parameterizations.** Persistence holds raw counts; kernels parameterize on
   read. Guarantees migration-free kernel swaps.
4. **Never hard-eliminate.** Soft evidence + floor ε; a wrong answer must be recoverable.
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
