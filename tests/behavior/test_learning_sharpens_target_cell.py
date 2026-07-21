from kym.config import EngineConfig, LearnerConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.learning.learner import Learner
from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import OutcomeStatus, SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore
from kym.types import SessionOutcome

_VS = ["x", "y"]


def _store() -> InMemoryStore:
    # Two objects, one attribute, both near-uniform -> IG of "a" is ~0.
    store = InMemoryStore(
        objects=[Object(id="o1"), Object(id="o2")],
        attributes=[Attribute(id="a", value_space=list(_VS))],
    )
    for o in ("o1", "o2"):
        store.put_cell(o, "a", Cell({"x": 1.0, "y": 1.0}, value_space=list(_VS)))
    return store


def _engine(store: InMemoryStore) -> InferenceEngine:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )


def test_repeated_play_sharpens_target_cell_information_gain() -> None:
    store = _store()
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = _engine(store)
    learner = Learner(store=store, policy=LearningPolicy(), config=LearnerConfig())
    target = "o1"

    # Fixed belief context: IG is a function of (attribute, belief). Evaluate at
    # the SAME belief before and after learning so the delta reflects only the
    # sharpened cell, not a changed belief.
    belief = kernel.init_belief({"o1", "o2"}, {"o1": 1.0, "o2": 1.0})
    ig_before = kernel.information_gain("a", belief)

    played = []  # keep refs so session id()s stay distinct (avoid obs_id dedup reuse)
    for _ in range(3):
        session = engine.start_session(SessionMode.GUESS)
        while True:
            ok, _why = engine.should_stop(session)
            if ok:
                break
            q = engine.select_question(session)
            assert q is not None
            cell = store.get_cell(target, q.id)
            answer = max(_VS, key=lambda v: cell.counts.get(v, 0.0))
            session = engine.apply_answer(session, q.id, answer)
        learner.record_session(
            session, SessionOutcome(OutcomeStatus.CONFIRMED, target_object_id=target)
        )
        played.append(session)

    ig_after = kernel.information_gain("a", belief)
    assert ig_after > ig_before
