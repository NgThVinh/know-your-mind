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
# Each object's true signature over (a,b,c,d). o1 differs from each other on
# exactly one attribute, so the right question isolates it.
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


def test_convergence_reaches_target_within_attribute_budget() -> None:
    store = _store()
    engine = _engine(store)
    target = "o1"
    session = engine.start_session(SessionMode.GUESS)
    steps = 0
    while True:
        ok, _why = engine.should_stop(session)
        if ok:
            break
        q = engine.select_question(session)
        assert q is not None
        session = engine.apply_answer(session, q.id, _truth(store, target, q.id))
        steps += 1
    ranked = engine.result(session).ranked
    assert ranked[0].object_id == target
    assert steps <= len(_ATTRS)  # sensible budget: no more than all attributes
