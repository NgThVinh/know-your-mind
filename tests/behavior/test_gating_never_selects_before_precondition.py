from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.storage.memory import InMemoryStore


def _store() -> InMemoryStore:
    gate = Attribute(id="gate", value_space=["open", "closed"])
    gated = Attribute(
        id="gated", value_space=["a", "b"], precondition=Predicate([("gate", {"open"})])
    )
    plain = Attribute(id="plain", value_space=["a", "b"])
    # No put_cell: this test cares only about WHICH attribute is selected, not
    # belief values. get_cell synthesizes the ignorance prior (prior-on-read),
    # so all attributes read as uniform -> IG ties break by list order.
    return InMemoryStore(objects=[Object(id="o1")], attributes=[plain, gate, gated])


def _engine(store: InMemoryStore) -> InferenceEngine:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )


# Fixed answers: plain->a, gate->open (unlocks gated), gated->a.
_ANSWERS = {"plain": "a", "gate": "open", "gated": "a"}


def test_gated_attribute_never_selected_before_precondition_holds() -> None:
    store = _store()
    engine = _engine(store)
    session = engine.start_session(SessionMode.GUESS)
    while True:
        ok, _why = engine.should_stop(session)
        if ok:
            break
        q = engine.select_question(session)
        assert q is not None
        # The invariant: while the gate is unanswered, the gated attribute can
        # never be the one selected.
        if "gate" not in session.answers:
            assert q.id != "gated", "gated selected before precondition holds"
        session = engine.apply_answer(session, q.id, _ANSWERS[q.id])
