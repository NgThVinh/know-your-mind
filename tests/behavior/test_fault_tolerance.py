from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore

_OBJECTS = ["o1", "o2", "o3", "o4", "o5"]
_ATTRS = ["a", "b", "c", "d"]
_VS = ["x", "y"]
_TRUTH = {
    "o1": {"a": "x", "b": "x", "c": "x", "d": "x"},
    "o2": {"a": "y", "b": "x", "c": "x", "d": "x"},
    "o3": {"a": "x", "b": "y", "c": "x", "d": "x"},
    "o4": {"a": "x", "b": "x", "c": "y", "d": "x"},
    "o5": {"a": "x", "b": "x", "c": "x", "d": "y"},
}


def _store() -> InMemoryStore:
    store = InMemoryStore(
        objects=[Object(id=o) for o in _OBJECTS],
        attributes=[Attribute(id=a, value_space=list(_VS)) for a in _ATTRS],
    )
    for o in _OBJECTS:
        for a in _ATTRS:
            true_v = _TRUTH[o][a]
            counts = {v: (9.0 if v == true_v else 1.0) for v in _VS}
            store.put_cell(o, a, Cell(counts, value_space=list(_VS)))
    return store


def _engine(store: InMemoryStore) -> InferenceEngine:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )


def _truth(store: InMemoryStore, obj: str, attr: str) -> str:
    cell = store.get_cell(obj, attr)
    return max(_VS, key=lambda v: cell.counts.get(v, 0.0))


def _flip(value: str) -> str:
    return "y" if value == "x" else "x"


def test_one_wrong_answer_keeps_target_recoverable() -> None:
    store = _store()
    engine = _engine(store)
    target = "o1"
    session = engine.start_session(SessionMode.GUESS)
    injected = False
    while True:
        ok, _why = engine.should_stop(session)
        if ok:
            break
        q = engine.select_question(session)
        assert q is not None
        answer = _truth(store, target, q.id)
        if not injected:  # inject exactly ONE wrong answer
            answer = _flip(answer)
            injected = True
        session = engine.apply_answer(session, q.id, answer)
    ranked = engine.result(session).ranked
    scores = {c.object_id: c.score for c in ranked}
    # Invariant 4 (hard guarantee): the target is NEVER hard-eliminated.
    assert scores[target] > 0.0
    # Behavior: with the remaining truthful answers, target recovers into the top tier.
    top_ids = [c.object_id for c in ranked[:2]]
    assert target in top_ids, f"target {target} not in top-2 {top_ids}; scores={scores}"
