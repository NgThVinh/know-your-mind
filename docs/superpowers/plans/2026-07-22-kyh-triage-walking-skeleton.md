# Know-Your-Health Triage — Walking Skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a minimal, non-diagnostic health triage app (`kyh_triage/`) on the frozen `kym`
core: an emergency red-flag pre-screen, then belief-driven questioning over a small hand-curated
condition set using the default `NaiveBayesKernel`, returning a framed differential — via a
headless orchestrator and an interactive CLI.

**Architecture:** A new sibling package `kyh_triage/` depends only on `kym` + stdlib (one-way
dependency, core untouched). `schema.py` seeds a store (validated truth table); `redflags.py`
runs a pre-screen (a gate, not evidence); `framing.py` holds non-diagnostic copy; `triage.py` is
the headless, deterministic orchestrator; `cli.py` is an interactive front end that owns its own
render loop (like `scripts/play.py`).

**Tech Stack:** Python 3.12+, fully type-annotated. `dataclass` value types. `uv` for runs. The
in-core `NaiveBayesKernel` + `SoftLikelihood` + `PreconditionGating`. No new dependencies.

**Reference spec:** `docs/superpowers/specs/2026-07-22-kyh-triage-walking-skeleton-design.md`.

## Global Constraints

- **`kym/` is frozen — zero changes.** `kyh_triage` imports only `kym.*` and the standard library.
  Task 6's AST test enforces this; also verify `git diff` touches nothing under `kym/`.
- **Fully type-annotated**, Python 3.12+. `dataclass` for value types.
- **Purity:** `schema.py`, `redflags.py`, `framing.py`, `triage.py` do no I/O (no `print`, no
  `input`). All terminal I/O lives in `cli.py`.
- **Non-diagnostic framing on every user-facing output.** The red-flag pre-screen runs *before*
  any belief-driven questioning; the first danger answer short-circuits to escalation.
- **Validated tuning (do not change without re-validating):** `confidence_threshold = 0.8`,
  `max_questions = 15`. With the Task-1 truth table, all seven conditions converge to themselves
  via `"confident"` in 5–8 questions (verified against the real engine during planning).
- **Determinism:** the orchestrator takes answers via an injected `AnswerFn`; tests script it.
- **Quality gate (all must be clean before a task is done):**
  ```
  uv run pytest -q
  uv run ruff check kym kyh_triage tests
  uv run ty check kym kyh_triage
  uv run ruff format --check .
  ```
- **Provenance note:** slice-1 seeds are written via `store.put_cell(...)` with no `Provenance`,
  matching the sanctioned `scripts/_toy.py` toy-proof precedent. The `SEED:kyh_handcurated`
  provenance tag and `Learner.seed` path arrive with the deferred data-ingestion slice.

---

### Task 1: Package scaffold + domain schema

**Files:**
- Create: `kyh_triage/__init__.py` (empty)
- Create: `kyh_triage/session_types.py`
- Create: `kyh_triage/schema.py`
- Create: `tests/kyh_triage/__init__.py` (empty)
- Test: `tests/kyh_triage/test_schema.py`

**Interfaces:**
- Produces:
  - `session_types.Question(id: str, prompt: str, value_space: list[str])` (frozen dataclass);
    `session_types.AnswerFn = Callable[[Question], str]`.
  - `schema.CONDITIONS: dict[str, str]` (condition_id → display name),
    `schema.SYMPTOMS: list[str]`, `schema.GATED_ATTR: str`, `schema.GATE_CLAUSE: tuple[str, set[str]]`,
    `schema.SYMPTOM_PROMPTS: dict[str, str]`, `schema.VALUE_SPACE: list[str]`,
    `schema.TRUTH: dict[str, dict[str, str]]` (values `"Y"`/`"N"`/`"W"`),
    `schema.build_triage_store() -> InMemoryStore`, `schema.display_names() -> dict[str, str]`.

- [ ] **Step 1: Create the two empty `__init__.py` files** so both packages are importable.

- [ ] **Step 2: Write `kyh_triage/session_types.py`**

```python
"""Shared value types for the triage app (kept separate to avoid an import
cycle between redflags.py and triage.py)."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    """A single question put to the user: an id, a human prompt, and its answers."""

    id: str
    prompt: str
    value_space: list[str]


AnswerFn = Callable[[Question], str]
```

- [ ] **Step 3: Write the failing test `tests/kyh_triage/test_schema.py`**

```python
import itertools

from kyh_triage import schema


def test_store_materializes_every_condition_symptom_cell() -> None:
    store = schema.build_triage_store()
    all_attrs = [*schema.SYMPTOMS, schema.GATED_ATTR]
    for cond in schema.CONDITIONS:
        for attr in all_attrs:
            cell = store.get_cell(cond, attr)
            assert sum(cell.counts.values()) == 50.0  # every cell is seeded (45+5 / 5+45 / 25+25)


def test_every_condition_pair_differs_on_at_least_two_strong_symptoms() -> None:
    all_attrs = [*schema.SYMPTOMS, schema.GATED_ATTR]
    for a, b in itertools.combinations(schema.CONDITIONS, 2):
        strong_opposite = sum(
            1 for s in all_attrs if {schema.TRUTH[a][s], schema.TRUTH[b][s]} == {"Y", "N"}
        )
        assert strong_opposite >= 2, f"{a} vs {b}: only {strong_opposite} discriminators"


def test_gated_attribute_has_a_precondition_on_cough() -> None:
    store = schema.build_triage_store()
    gated = store.get_attribute(schema.GATED_ATTR)
    assert gated.precondition is not None
    assert gated.precondition.clauses == [("cough", {"yes"})]
```

- [ ] **Step 4: Run it — expect failure** (`ModuleNotFoundError: kyh_triage.schema`).
  Run: `uv run pytest tests/kyh_triage/test_schema.py -q`

- [ ] **Step 5: Write `kyh_triage/schema.py`**

```python
"""Hand-curated domain content for the triage walking skeleton.

Conditions (objects), symptoms (attributes, incl. one gated), human prompts,
display names, and a truth table from which Dirichlet seed counts are derived.
All domain vocabulary lives here so the kym core stays domain-agnostic. Mirrors
scripts/_toy.py's build_toy_store() pattern. The truth table was validated
against the real engine: every condition converges to itself (see plan).
"""

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.storage.memory import InMemoryStore

CONDITIONS: dict[str, str] = {
    "common_cold": "Common cold",
    "influenza": "Influenza (flu)",
    "covid19": "COVID-19",
    "allergic_rhinitis": "Allergic rhinitis",
    "migraine": "Migraine",
    "tension_headache": "Tension headache",
    "gastroenteritis": "Gastroenteritis",
}

SYMPTOMS: list[str] = [
    "fever", "cough", "sore_throat", "runny_nose", "sneezing", "headache",
    "body_aches", "fatigue", "nausea", "diarrhea", "loss_of_smell",
    "itchy_eyes", "photophobia", "abdominal_pain",
]

GATED_ATTR = "cough_productive"
GATE_CLAUSE: tuple[str, set[str]] = ("cough", {"yes"})

SYMPTOM_PROMPTS: dict[str, str] = {
    "fever": "Do you have a fever?",
    "cough": "Do you have a cough?",
    "sore_throat": "Do you have a sore throat?",
    "runny_nose": "Do you have a runny or blocked nose?",
    "sneezing": "Are you sneezing a lot?",
    "headache": "Do you have a headache?",
    "body_aches": "Do you have body or muscle aches?",
    "fatigue": "Are you unusually tired or fatigued?",
    "nausea": "Do you feel nauseous?",
    "diarrhea": "Do you have diarrhea?",
    "loss_of_smell": "Have you lost your sense of smell or taste?",
    "itchy_eyes": "Are your eyes itchy or watery?",
    "photophobia": "Does bright light bother your eyes?",
    "abdominal_pain": "Do you have abdominal (stomach) pain?",
    "cough_productive": "Is your cough productive (bringing up phlegm)?",
}

VALUE_SPACE: list[str] = ["yes", "no"]

# Y strong-yes, N strong-no, W weak/uncertain. Column order == SYMPTOMS + [GATED_ATTR].
#                     fev cou sor run sne hea bod fat nau dia los itc pho abd  cough_prod
_TRUTH_ROWS: dict[str, str] = {
    "common_cold":       "N   Y   Y   Y   Y   N   N   W   N   N   N   N   N   N    N",
    "influenza":         "Y   Y   Y   W   N   Y   Y   Y   W   N   N   N   N   N    W",
    "covid19":           "Y   Y   N   W   N   W   Y   Y   N   W   Y   N   N   N    N",
    "allergic_rhinitis": "N   N   N   Y   Y   N   N   N   N   N   W   Y   N   N    N",
    "migraine":          "N   N   N   N   N   Y   N   W   Y   N   N   N   Y   N    N",
    "tension_headache":  "N   N   N   N   N   Y   W   W   N   N   N   N   N   N    N",
    "gastroenteritis":   "W   N   N   N   N   N   W   W   Y   Y   N   N   N   Y    N",
}

_ALL_ATTRS: list[str] = [*SYMPTOMS, GATED_ATTR]
_COUNTS: dict[str, dict[str, float]] = {
    "Y": {"yes": 45.0, "no": 5.0},
    "N": {"yes": 5.0, "no": 45.0},
    "W": {"yes": 25.0, "no": 25.0},
}

TRUTH: dict[str, dict[str, str]] = {
    cond: dict(zip(_ALL_ATTRS, row.split(), strict=True)) for cond, row in _TRUTH_ROWS.items()
}


def build_triage_store() -> InMemoryStore:
    """Seed and return an in-memory store: conditions x symptoms with hand-curated counts."""
    objects = [Object(id=c, labels={"display": name}) for c, name in CONDITIONS.items()]
    attributes: list[Attribute] = [
        Attribute(id=s, value_space=list(VALUE_SPACE)) for s in SYMPTOMS
    ]
    attributes.append(
        Attribute(
            id=GATED_ATTR,
            value_space=list(VALUE_SPACE),
            precondition=Predicate(clauses=[GATE_CLAUSE]),
        )
    )
    store = InMemoryStore(objects=objects, attributes=attributes)
    for cond in CONDITIONS:
        for attr in _ALL_ATTRS:
            counts = dict(_COUNTS[TRUTH[cond][attr]])
            store.put_cell(cond, attr, Cell(counts, value_space=list(VALUE_SPACE)))
    return store


def display_names() -> dict[str, str]:
    """condition_id -> human-readable name, for framing the differential."""
    return dict(CONDITIONS)
```

- [ ] **Step 6: Run tests — expect PASS.** Run: `uv run pytest tests/kyh_triage/test_schema.py -q`
- [ ] **Step 7: Clean checks.** Run: `uv run ruff check kyh_triage tests/kyh_triage` and
  `uv run ty check kyh_triage` and `uv run ruff format kyh_triage tests/kyh_triage`. Fix any findings.
- [ ] **Step 8: Commit.**
```bash
git add kyh_triage/__init__.py kyh_triage/session_types.py kyh_triage/schema.py \
        tests/kyh_triage/__init__.py tests/kyh_triage/test_schema.py
git commit -m "feat(kyh): domain schema + validated triage truth-table store"
```

---

### Task 2: Non-diagnostic framing copy

**Files:**
- Create: `kyh_triage/framing.py`
- Test: `tests/kyh_triage/test_framing.py`

**Interfaces:**
- Consumes: `kym.kernel.base.Candidate` (has `.object_id: str`, `.score: float`).
- Produces: `framing.DISCLAIMER: str`; `framing.escalation_message(flag_label: str) -> str`;
  `framing.format_differential(ranked: list[Candidate], display_names: dict[str, str], k: int = 3) -> str`.

- [ ] **Step 1: Write the failing test `tests/kyh_triage/test_framing.py`**

```python
from kym.kernel.base import Candidate

from kyh_triage import framing


def test_disclaimer_is_non_diagnostic() -> None:
    assert "not a diagnosis" in framing.DISCLAIMER.lower()


def test_escalation_message_says_seek_emergency_care() -> None:
    msg = framing.escalation_message("severe chest pain").lower()
    assert "seek emergency care" in msg
    assert "severe chest pain" in msg


def test_differential_is_framed_non_diagnostically_and_names_conditions() -> None:
    ranked = [Candidate(object_id="common_cold", score=0.72),
              Candidate(object_id="influenza", score=0.18)]
    text = framing.format_differential(ranked, {"common_cold": "Common cold",
                                                 "influenza": "Influenza (flu)"})
    assert "not a diagnosis" in text.lower()
    assert "Common cold" in text
```

- [ ] **Step 2: Run it — expect failure** (`ModuleNotFoundError: kyh_triage.framing`).
  Run: `uv run pytest tests/kyh_triage/test_framing.py -q`

- [ ] **Step 3: Write `kyh_triage/framing.py`**

```python
"""Non-diagnostic, user-facing copy. Pure string builders — no I/O. Every
user-facing message in the app is produced here."""

from kym.kernel.base import Candidate

DISCLAIMER: str = (
    "This tool provides general information only. It is NOT a diagnosis and NOT a "
    "substitute for professional medical care. If you are worried about your health, "
    "please contact a qualified clinician."
)


def escalation_message(flag_label: str) -> str:
    """Urgent, unambiguous escalation copy naming the reported red-flag symptom."""
    return (
        f"Your answer about {flag_label} may indicate a medical emergency. "
        "Please seek emergency care now — call your local emergency number or go to the "
        "nearest emergency department. This tool cannot help further, and this is not a "
        "diagnosis."
    )


def format_differential(
    ranked: list[Candidate], display_names: dict[str, str], k: int = 3
) -> str:
    """Render the top-k conditions as a framed, non-diagnostic differential."""
    lines = [
        "Based on your answers, here are some possibilities to discuss with a clinician "
        "— this is NOT a diagnosis:",
    ]
    for i, cand in enumerate(ranked[:k], 1):
        name = display_names.get(cand.object_id, cand.object_id)
        lines.append(f"  {i}. {name}  (relative likelihood {cand.score:.0%})")
    lines.append(
        "Seek care promptly if symptoms are severe, rapidly worsening, or you are "
        f"concerned. {DISCLAIMER}"
    )
    return "\n".join(lines)
```

- [ ] **Step 4: Run tests — expect PASS.** Run: `uv run pytest tests/kyh_triage/test_framing.py -q`
- [ ] **Step 5: Clean checks** (`ruff check` / `ty check` / `ruff format` on `kyh_triage tests/kyh_triage`). Fix findings.
- [ ] **Step 6: Commit.**
```bash
git add kyh_triage/framing.py tests/kyh_triage/test_framing.py
git commit -m "feat(kyh): non-diagnostic framing copy (disclaimer, escalation, differential)"
```

---

### Task 3: Red-flag pre-screen

**Files:**
- Create: `kyh_triage/redflags.py`
- Test: `tests/kyh_triage/test_redflags.py`

**Interfaces:**
- Consumes: `session_types.Question`, `session_types.AnswerFn`; `framing.escalation_message`.
- Produces:
  - `redflags.RedFlag(id, prompt, label, danger_value="yes", value_space=("yes","no"))` (frozen).
  - `redflags.Escalation(triggered_by: str, message: str)` (frozen).
  - `redflags.RED_FLAGS: list[RedFlag]` (the fixed seven).
  - `redflags.RedFlagScreen(flags: list[RedFlag] | None = None)` with
    `.run(answer_fn: AnswerFn) -> Escalation | None` — asks in order, returns `Escalation` on the
    first `danger_value`, else `None`.

- [ ] **Step 1: Write the failing test `tests/kyh_triage/test_redflags.py`**

```python
from kyh_triage.redflags import RED_FLAGS, Escalation, RedFlagScreen
from kyh_triage.session_types import Question


def _answer_all(value: str):
    def answer(_q: Question) -> str:
        return value
    return answer


def test_all_clear_returns_none() -> None:
    assert RedFlagScreen().run(_answer_all("no")) is None


def test_first_danger_answer_escalates_with_message() -> None:
    result = RedFlagScreen().run(_answer_all("yes"))
    assert isinstance(result, Escalation)
    assert result.triggered_by == RED_FLAGS[0].id
    assert "seek emergency care" in result.message.lower()


def test_asks_in_order_and_stops_at_first_danger() -> None:
    asked: list[str] = []
    target = RED_FLAGS[2].id

    def answer(q: Question) -> str:
        asked.append(q.id)
        return "yes" if q.id == target else "no"

    result = RedFlagScreen().run(answer)
    assert isinstance(result, Escalation)
    assert result.triggered_by == target
    assert asked == [RED_FLAGS[0].id, RED_FLAGS[1].id, RED_FLAGS[2].id]  # stopped, didn't ask more
```

- [ ] **Step 2: Run it — expect failure** (`ModuleNotFoundError: kyh_triage.redflags`).
  Run: `uv run pytest tests/kyh_triage/test_redflags.py -q`

- [ ] **Step 3: Write `kyh_triage/redflags.py`**

```python
"""Emergency red-flag pre-screen.

Red flags are a GATE, not evidence: they are not attributes in the store and
never feed the belief. This logic lives wholly in the app; the kym core never
learns the concept of "danger".
"""

from dataclasses import dataclass

from kyh_triage import framing
from kyh_triage.session_types import AnswerFn, Question


@dataclass(frozen=True)
class RedFlag:
    """One emergency screening question. `label` is a short noun phrase for the
    escalation message; `danger_value` is the answer that triggers escalation."""

    id: str
    prompt: str
    label: str
    danger_value: str = "yes"
    value_space: tuple[str, ...] = ("yes", "no")


@dataclass(frozen=True)
class Escalation:
    """Result of a positive red-flag screen: which flag fired and the message."""

    triggered_by: str
    message: str


RED_FLAGS: list[RedFlag] = [
    RedFlag("chest_pain", "Are you having severe chest pain or pressure?", "severe chest pain"),
    RedFlag(
        "difficulty_breathing",
        "Are you having difficulty breathing or shortness of breath?",
        "difficulty breathing",
    ),
    RedFlag(
        "sudden_severe_headache",
        "Did a severe headache begin suddenly (the worst of your life)?",
        "a sudden severe headache",
    ),
    RedFlag("confusion", "Are you confused or is it hard to stay awake?", "confusion or drowsiness"),
    RedFlag(
        "stiff_neck_with_fever",
        "Do you have a stiff neck together with a fever?",
        "a stiff neck with fever",
    ),
    RedFlag("fainting", "Have you fainted or nearly fainted?", "fainting"),
    RedFlag(
        "uncontrolled_bleeding", "Do you have bleeding that will not stop?", "uncontrolled bleeding"
    ),
]


class RedFlagScreen:
    """Runs the fixed red-flag checklist in order, escalating on the first danger answer."""

    def __init__(self, flags: list[RedFlag] | None = None) -> None:
        self._flags = RED_FLAGS if flags is None else flags

    def run(self, answer_fn: AnswerFn) -> Escalation | None:
        for flag in self._flags:
            question = Question(id=flag.id, prompt=flag.prompt, value_space=list(flag.value_space))
            if answer_fn(question) == flag.danger_value:
                return Escalation(
                    triggered_by=flag.id, message=framing.escalation_message(flag.label)
                )
        return None
```

- [ ] **Step 4: Run tests — expect PASS.** Run: `uv run pytest tests/kyh_triage/test_redflags.py -q`
- [ ] **Step 5: Clean checks** on `kyh_triage tests/kyh_triage`. Fix findings.
- [ ] **Step 6: Commit.**
```bash
git add kyh_triage/redflags.py tests/kyh_triage/test_redflags.py
git commit -m "feat(kyh): emergency red-flag pre-screen (gate, not evidence)"
```

---

### Task 4: Headless triage orchestrator

**Files:**
- Create: `kyh_triage/triage.py`
- Test: `tests/kyh_triage/test_triage.py`

**Interfaces:**
- Consumes: `schema` (`build_triage_store`, `SYMPTOM_PROMPTS`, `display_names`, `TRUTH`),
  `redflags` (`RedFlagScreen`, `Escalation`, `RED_FLAGS`), `framing.format_differential`,
  `session_types` (`Question`, `AnswerFn`), and the kym engine stack.
- Produces:
  - `triage.CONFIDENCE_THRESHOLD = 0.8`, `triage.MAX_QUESTIONS = 15`.
  - `triage.build_engine(store: InMemoryStore) -> InferenceEngine`.
  - `triage.Differential(ranked: list[Candidate], text: str)` (frozen).
  - `triage.TriageResult(escalation: Escalation | None, differential: Differential | None, questions_asked: int)` (frozen).
  - `triage.TriageSession(store, engine, screen: RedFlagScreen, display_names: dict[str,str])`
    with `.run(answer_fn: AnswerFn) -> TriageResult`.

- [ ] **Step 1: Write the failing test `tests/kyh_triage/test_triage.py`**

```python
from kyh_triage import schema
from kyh_triage.redflags import RED_FLAGS, RedFlagScreen
from kyh_triage.session_types import Question
from kyh_triage.triage import MAX_QUESTIONS, TriageSession, build_engine

_RED_FLAG_IDS = {f.id for f in RED_FLAGS}


def _make_session() -> TriageSession:
    store = schema.build_triage_store()
    return TriageSession(store, build_engine(store), RedFlagScreen(), schema.display_names())


def _patient(condition: str, asked: list[str] | None = None):
    """Answer 'no' to all red flags; answer symptoms from the truth table (Y->yes else no)."""
    truth = schema.TRUTH[condition]

    def answer(q: Question) -> str:
        if asked is not None:
            asked.append(q.id)
        if q.id in _RED_FLAG_IDS:
            return "no"
        return "yes" if truth.get(q.id) == "Y" else "no"

    return answer


def test_red_flag_escalates_before_any_triage_question() -> None:
    def answer(q: Question) -> str:
        return "yes" if q.id == RED_FLAGS[0].id else "no"

    result = _make_session().run(answer)
    assert result.escalation is not None
    assert result.differential is None
    assert result.questions_asked == 0


def test_cold_like_patient_converges_to_common_cold_by_confidence() -> None:
    result = _make_session().run(_patient("common_cold"))
    assert result.escalation is None
    assert result.differential is not None
    assert result.differential.ranked[0].object_id == "common_cold"
    assert result.questions_asked < MAX_QUESTIONS  # stopped on confidence, not the cap


def test_gated_question_only_asked_after_cough_is_yes() -> None:
    asked: list[str] = []
    _make_session().run(_patient("influenza", asked))  # influenza: cough == Y
    if schema.GATED_ATTR in asked:
        assert asked.index("cough") < asked.index(schema.GATED_ATTR)


def test_gated_question_never_asked_when_cough_is_no() -> None:
    asked: list[str] = []
    _make_session().run(_patient("migraine", asked))  # migraine: cough == N
    assert schema.GATED_ATTR not in asked
```

- [ ] **Step 2: Run it — expect failure** (`ModuleNotFoundError: kyh_triage.triage`).
  Run: `uv run pytest tests/kyh_triage/test_triage.py -q`

- [ ] **Step 3: Write `kyh_triage/triage.py`**

```python
"""Headless triage orchestration: red-flag pre-screen -> engine questioning ->
framed differential. Deterministic and I/O-free; answers arrive via an injected
AnswerFn so the whole flow is unit-testable."""

from dataclasses import dataclass

from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.base import Candidate
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode
from kym.storage.memory import InMemoryStore

from kyh_triage import framing, schema
from kyh_triage.redflags import Escalation, RedFlagScreen
from kyh_triage.session_types import AnswerFn, Question

# Validated against the real engine during planning: every condition converges
# to itself via "confident" in 5-8 questions. Do not change without re-validating.
CONFIDENCE_THRESHOLD = 0.8
MAX_QUESTIONS = 15


def build_engine(store: InMemoryStore) -> InferenceEngine:
    """Wire the default kernel + engine with the validated triage tuning."""
    kernel = NaiveBayesKernel(
        store=store,
        likelihood=SoftLikelihood(),
        config=NaiveBayesConfig(confidence_threshold=CONFIDENCE_THRESHOLD),
    )
    return InferenceEngine(
        store=store,
        kernel=kernel,
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=MAX_QUESTIONS),
    )


@dataclass(frozen=True)
class Differential:
    """A framed, non-diagnostic ranking of candidate conditions."""

    ranked: list[Candidate]
    text: str


@dataclass(frozen=True)
class TriageResult:
    """The outcome of a triage run: either an escalation or a differential."""

    escalation: Escalation | None
    differential: Differential | None
    questions_asked: int


class TriageSession:
    """Orchestrates one triage: pre-screen first, then belief-driven questioning."""

    def __init__(
        self,
        store: InMemoryStore,
        engine: InferenceEngine,
        screen: RedFlagScreen,
        display_names: dict[str, str],
    ) -> None:
        self._store = store
        self._engine = engine
        self._screen = screen
        self._display_names = display_names

    def run(self, answer_fn: AnswerFn) -> TriageResult:
        escalation = self._screen.run(answer_fn)
        if escalation is not None:
            return TriageResult(escalation=escalation, differential=None, questions_asked=0)

        session = self._engine.start_session(SessionMode.GUESS)
        asked = 0
        while True:
            stop, _why = self._engine.should_stop(session)
            if stop:
                break
            attr = self._engine.select_question(session)
            if attr is None:
                break
            question = Question(
                id=attr.id,
                prompt=schema.SYMPTOM_PROMPTS.get(attr.id, attr.id),
                value_space=list(attr.value_space),
            )
            session = self._engine.apply_answer(session, attr.id, answer_fn(question))
            asked += 1

        ranked = self._engine.result(session).ranked
        differential = Differential(
            ranked=ranked,
            text=framing.format_differential(ranked, self._display_names),
        )
        return TriageResult(escalation=None, differential=differential, questions_asked=asked)
```

- [ ] **Step 4: Run tests — expect PASS.** Run: `uv run pytest tests/kyh_triage/test_triage.py -q`
- [ ] **Step 5: Clean checks** on `kyh_triage tests/kyh_triage`. Fix findings.
- [ ] **Step 6: Commit.**
```bash
git add kyh_triage/triage.py tests/kyh_triage/test_triage.py
git commit -m "feat(kyh): headless triage orchestrator (pre-screen -> questioning -> differential)"
```

---

### Task 5: Interactive CLI + smoke test

**Files:**
- Create: `kyh_triage/cli.py`
- Modify: `pyproject.toml` (add a per-file lint ignore for the CLI's prints)
- Test: `tests/behavior/test_kyh_cli_smoke.py`

**Interfaces:**
- Consumes: `schema`, `redflags` (`RedFlagScreen`, `RED_FLAGS`), `framing`, `triage`
  (`build_engine`), `session_types.Question`, and the kym engine loop API.
- Produces: `cli.main() -> int`; runnable as `uv run python -m kyh_triage.cli`.

**Design notes:**
- The CLI owns its own render loop (like `scripts/play.py`) so it can redraw the live top-k each
  step; it reuses `build_engine`, `RedFlagScreen`, `framing`, and `schema` — the only duplication
  is the ~6-line drive loop, matching the repo's existing script pattern.
- **Pinned disclaimer:** `framing.DISCLAIMER` is printed as part of the cleared/redrawn header on
  every frame, so it never scrolls away.
- **Fat-finger confirmation** lives in the CLI's answer function: when the user gives a red flag's
  danger answer, it asks "are you sure?" once; only a confirmed danger answer is returned.

- [ ] **Step 1: Add the per-file lint ignore in `pyproject.toml`** under
  `[tool.ruff.lint.per-file-ignores]` (the CLI prints and reads input by design):

```toml
# The kyh_triage CLI is a demo entry point: printing to the terminal is its purpose.
"kyh_triage/cli.py" = ["T201"]
```

- [ ] **Step 2: Write the failing smoke test `tests/behavior/test_kyh_cli_smoke.py`**

```python
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cli_runs_to_completion_with_piped_no_answers() -> None:
    # Answer "2" (= "no") to every question: clears all red flags, then triages
    # until the engine stops (confidence or the question cap). Enough lines to
    # cover the 7 red flags + up to MAX_QUESTIONS triage questions.
    answers = "2\n" * 30
    result = subprocess.run(
        [sys.executable, "-m", "kyh_triage.cli"],
        input=answers,
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, f"cli failed:\n{result.stdout}\n{result.stderr}"
    assert "not a diagnosis" in result.stdout.lower()
```

- [ ] **Step 3: Run it — expect failure** (`No module named kyh_triage.cli`).
  Run: `uv run pytest tests/behavior/test_kyh_cli_smoke.py -q`

- [ ] **Step 4: Write `kyh_triage/cli.py`**

```python
"""Interactive triage demo. Pinned non-diagnostic disclaimer, emergency
pre-screen with fat-finger confirmation, then belief-driven questioning with a
live top-k view. Pure stdlib. Run: uv run python -m kyh_triage.cli"""

import sys

from kym.kernel.base import Candidate
from kym.model.enums import SessionMode

from kyh_triage import framing, schema
from kyh_triage.redflags import RED_FLAGS, RedFlagScreen
from kyh_triage.session_types import Question
from kyh_triage.triage import build_engine

_CLEAR = "\033[2J\033[H"
_RED_FLAG_IDS = {f.id for f in RED_FLAGS}
TOP_K = 3


def _header() -> str:
    return f"KNOW-YOUR-HEALTH TRIAGE (demo)\n{framing.DISCLAIMER}\n{'-' * 72}"


def _ask(question: Question) -> str | None:
    """Prompt for one answer; return the chosen value, or None to quit."""
    options = "  ".join(f"[{i}] {v}" for i, v in enumerate(question.value_space, 1))
    while True:
        print(f"\n {question.prompt}")
        print(f"   {options}   [q] quit")
        try:
            raw = input(" > ").strip()
        except EOFError:
            return None
        if raw == "q":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(question.value_space):
            return question.value_space[int(raw) - 1]
        print(" (invalid choice)")


def _confirm(label: str) -> bool:
    print(f"\n You indicated: {label}. Type 'y' to confirm, anything else to re-answer.")
    try:
        return input(" confirm > ").strip().lower() == "y"
    except EOFError:
        return True


def _answer(question: Question, *, danger_value: str, label: str | None) -> str | None:
    """CLI answer with fat-finger confirmation on a red flag's danger answer."""
    choice = _ask(question)
    if choice is None:
        return None
    if label is not None and choice == danger_value and not _confirm(label):
        return _answer(question, danger_value=danger_value, label=label)
    return choice


def _format_top_k(ranked: list[Candidate]) -> str:
    names = schema.display_names()
    lines = [" CURRENT POSSIBILITIES (not a diagnosis)"]
    for i, cand in enumerate(ranked[:TOP_K], 1):
        lines.append(f"  {i}. {names.get(cand.object_id, cand.object_id):20} {cand.score:.0%}")
    return "\n".join(lines)


def main() -> int:
    store = schema.build_triage_store()
    engine = build_engine(store)

    # 1. Emergency pre-screen (with fat-finger confirmation).
    print(_CLEAR + _header())
    for flag in RED_FLAGS:
        q = Question(id=flag.id, prompt=flag.prompt, value_space=list(flag.value_space))
        answer = _answer(q, danger_value=flag.danger_value, label=flag.label)
        if answer is None:
            print("\n (ended)")
            return 0
        if answer == flag.danger_value:
            print(_CLEAR + _header())
            print("\n" + framing.escalation_message(flag.label))
            return 0

    # 2. Belief-driven questioning with a live top-k.
    session = engine.start_session(SessionMode.GUESS)
    while True:
        ranked = engine.result(session).ranked
        stop, _why = engine.should_stop(session)
        print(_CLEAR + _header())
        print("\n" + _format_top_k(ranked))
        if stop:
            print("\n" + framing.format_differential(ranked, schema.display_names()))
            return 0
        attr = engine.select_question(session)
        if attr is None:
            print("\n" + framing.format_differential(ranked, schema.display_names()))
            return 0
        q = Question(
            id=attr.id,
            prompt=schema.SYMPTOM_PROMPTS.get(attr.id, attr.id),
            value_space=list(attr.value_space),
        )
        answer = _answer(q, danger_value="", label=None)  # no red-flag confirm during triage
        if answer is None:
            print("\n (ended)")
            return 0
        session = engine.apply_answer(session, attr.id, answer)


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Run the smoke test — expect PASS.** Run: `uv run pytest tests/behavior/test_kyh_cli_smoke.py -q`
- [ ] **Step 6: Manual check (optional but recommended).** Run: `uv run python -m kyh_triage.cli`
  — answer "no" to red flags, then a few symptoms; confirm the disclaimer stays pinned, the top-k
  updates, and a framed differential prints. Answer "yes" to a red flag to see the confirm +
  escalation path.
- [ ] **Step 7: Clean checks.** `uv run ruff check kyh_triage tests` · `uv run ty check kyh_triage`
  · `uv run ruff format kyh_triage tests`. Fix findings.
- [ ] **Step 8: Commit.**
```bash
git add kyh_triage/cli.py tests/behavior/test_kyh_cli_smoke.py pyproject.toml
git commit -m "feat(kyh): interactive triage CLI with pinned disclaimer + red-flag confirmation"
```

---

### Task 6: Dependency-direction guard

**Files:**
- Test: `tests/kyh_triage/test_dependency.py`

**Interfaces:** none produced; this is a pure invariant test.

- [ ] **Step 1: Write the test `tests/kyh_triage/test_dependency.py`**

```python
import ast
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parents[2] / "kyh_triage"
_ALLOWED_LOCAL = {"kym", "kyh_triage"}


def _imported_roots() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for py in sorted(_PKG.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.extend((py.name, alias.name.split(".")[0]) for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.append((py.name, node.module.split(".")[0]))
    return found


def test_kyh_triage_imports_only_kym_and_stdlib() -> None:
    stdlib = sys.stdlib_module_names
    disallowed = [
        f"{fname}: {root}"
        for fname, root in _imported_roots()
        if root not in _ALLOWED_LOCAL and root not in stdlib
    ]
    assert not disallowed, f"kyh_triage may import only kym/stdlib; found: {disallowed}"
```

- [ ] **Step 2: Run it — expect PASS** (all modules already obey the rule).
  Run: `uv run pytest tests/kyh_triage/test_dependency.py -q`
- [ ] **Step 3: Verify the core is untouched.** Run: `git diff --name-only main -- kym/`
  Expected: **no output** (nothing under `kym/` changed on this branch).
- [ ] **Step 4: Clean checks** on `tests/kyh_triage`. Fix findings.
- [ ] **Step 5: Commit.**
```bash
git add tests/kyh_triage/test_dependency.py
git commit -m "test(kyh): guard the kyh_triage -> kym one-way dependency direction"
```

---

### Task 7: Housekeeping — mark Phase 2 started

**Files:**
- Modify: `CLAUDE.md` (the "Current phase" section)
- Modify: `docs/roadmap.md` (Phase 2 status)

> **Coordination note:** this branch has had concurrent edits to `docs/roadmap.md`. **Re-read both
> files immediately before editing** and make the smallest surgical change; do not clobber other
> content.

- [ ] **Step 1: Update `CLAUDE.md`.** Replace the section that currently begins
  `## Current phase: PHASE 1 (stabilize the core) — Phase 2 is OFF-LIMITS` and its two bullets with:

```markdown
## Current phase: PHASE 2 (domain apps on the frozen core)

Phase 1 is complete: the core `kym/` and its default `NaiveBayesKernel` are stable, and their
public interfaces are **frozen** — changing them is a deliberate, reviewed break (`roadmap.md`).

- **`kym/` is frozen.** Build Phase 2 work in sibling packages (`kyh_triage/`, later
  `kym_kernels/…`) that depend on the core — never by modifying `kym/`. If a task seems to
  require a change inside `kym/`, stop and flag it: the seam is being drawn in the wrong place.
- **Active slice:** the Know-Your-Health triage walking skeleton (`kyh_triage/`) — a
  non-diagnostic triage app on the default kernel
  (`docs/superpowers/specs/2026-07-22-kyh-triage-walking-skeleton-design.md`).
- Deferred Phase-2 work (heavy `noisy_or` kernel, real-data ingestion, learning lock, Vietnamese
  NL agent, web front end) stays out until its own slice — see `roadmap.md`.
```

- [ ] **Step 2: Update `docs/roadmap.md`.** In the Phase 2 heading, change the `(DEFERRED)` marker
  to `(IN PROGRESS)`, and add — directly under that heading — a short pointer:

```markdown
> **Slice 1 (in progress):** Know-Your-Health triage *walking skeleton* — non-diagnostic triage
> on the default kernel over a hand-curated seed, built entirely on the frozen core. Spec:
> `docs/superpowers/specs/2026-07-22-kyh-triage-walking-skeleton-design.md`. The remaining Phase-2
> items below (heavy kernel, real-data ingestion, learning lock, NL agent, web) follow as their
> own slices.
```

- [ ] **Step 3: Sanity check** — nothing in `kym/` changed; docs render.
  Run: `git diff --name-only` (expect only `CLAUDE.md` and `docs/roadmap.md`).
- [ ] **Step 4: Commit.**
```bash
git add CLAUDE.md docs/roadmap.md
git commit -m "docs: mark Phase 2 started with the kyh_triage walking skeleton"
```

---

## Final verification (after all tasks)

- [ ] Full suite + gates clean:
  ```
  uv run pytest -q
  uv run ruff check kym kyh_triage tests
  uv run ty check kym kyh_triage
  uv run ruff format --check .
  ```
- [ ] `git diff --name-only main -- kym/` prints nothing (core untouched).
- [ ] Manual CLI run shows both paths: red-flag escalation, and a normal framed differential with
  the pinned disclaimer.

## Self-review (planning)

- **Spec coverage:** package layout ✓ (Task 1–6), red-flag pre-screen ✓ (Task 3, timing enforced
  in Task 4 test), non-diagnostic framing ✓ (Task 2 + asserted in Tasks 4/5), gating example ✓
  (Task 1 schema + Task 4 tests), near-twin constraint ✓ (Task 1 test), dependency guard ✓
  (Task 6), housekeeping ✓ (Task 7), deferred items untouched ✓.
- **Placeholder scan:** no `TBD`/`TODO`; the two tuning values are concrete and validated.
- **Type consistency:** `Question`/`AnswerFn` (session_types) used identically across redflags,
  triage, cli; `Candidate` consumed from `kym.kernel.base` in framing/triage/cli; `Escalation`,
  `Differential`, `TriageResult` field names match between definition (Task 4) and tests.
- **Import-cycle check:** `session_types` (no local imports) ← `framing` (kym only) ←
  `redflags` (session_types, framing) ← `triage`/`cli` (schema, redflags, framing, session_types).
  Acyclic.
