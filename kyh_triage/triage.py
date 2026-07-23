"""Headless triage orchestration: red-flag pre-screen -> engine questioning ->
framed differential. Deterministic and I/O-free; answers arrive via an injected
AnswerFn so the whole flow is unit-testable."""

from dataclasses import dataclass

from kyh_triage import framing, schema
from kyh_triage.redflags import Escalation, RedFlagScreen
from kyh_triage.session_types import AnswerFn, Question
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.base import Candidate
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode
from kym.storage.memory import InMemoryStore

# Validated against the real engine during planning: every condition converges
# to itself via "confident" in 5-8 questions. Do not change without re-validating.
CONFIDENCE_THRESHOLD = 0.8
MAX_QUESTIONS = 15


def build_kernel(store: InMemoryStore) -> NaiveBayesKernel:
    """The validated triage tuning's kernel, exposed separately from
    build_engine so callers needing direct kernel access (kyh_debug's
    Debugger requires store+kernel+engine separately) don't have to reach
    inside InferenceEngine, which keeps its kernel private by design."""
    return NaiveBayesKernel(
        store=store,
        likelihood=SoftLikelihood(),
        config=NaiveBayesConfig(confidence_threshold=CONFIDENCE_THRESHOLD),
    )


def build_engine(store: InMemoryStore) -> InferenceEngine:
    """Wire the default kernel + engine with the validated triage tuning."""
    return InferenceEngine(
        store=store,
        kernel=build_kernel(store),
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
