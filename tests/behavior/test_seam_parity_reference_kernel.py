from kym.config import EngineConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.base import BeliefState, Candidate, InferenceKernel, KernelResult
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


class _RefBelief(BeliefState):
    """Uniform-over-candidates belief for the reference kernel."""

    def __init__(self, candidates: set[str]) -> None:
        self.candidates = candidates


class ReferenceKernel(InferenceKernel):
    """Trivial kernel: uniform belief, IG always 0, never conclusive. Proves the
    engine drives ANY InferenceKernel through the full loop (seam parity). Lives
    in the test -- never in kym/ (invariant 2).
    """

    def init_belief(self, candidates: set[str], _priors: dict[str, float]) -> BeliefState:
        return _RefBelief(set(candidates))

    def update(self, belief: BeliefState, _attribute_id: str, _answer: str) -> BeliefState:
        return belief  # uniform is unchanged by any answer

    def information_gain(self, _attribute_id: str, _belief: BeliefState) -> float:
        return 0.0

    def result(self, belief: BeliefState) -> KernelResult:
        assert isinstance(belief, _RefBelief)
        objs = sorted(belief.candidates)
        score = 1.0 / len(objs) if objs else 0.0
        return KernelResult(
            ranked=[Candidate(object_id=o, score=score) for o in objs],
            is_normalized=True,
            meta={},
        )

    def is_conclusive(self, _belief: BeliefState) -> tuple[bool, str]:
        return (False, "")

    def advise_pruning(self, _belief: BeliefState) -> set[str] | None:
        return None

    def summarize(self, belief: BeliefState) -> dict:
        assert isinstance(belief, _RefBelief)
        return {"candidates": sorted(belief.candidates)}


def _store() -> InMemoryStore:
    store = InMemoryStore(
        objects=[Object(id=o) for o in ("o1", "o2", "o3")],
        attributes=[Attribute(id=a, value_space=["x", "y"]) for a in ("a", "b")],
    )
    for o in ("o1", "o2", "o3"):
        for a in ("a", "b"):
            store.put_cell(o, a, Cell({"x": 1.0, "y": 1.0}, value_space=["x", "y"]))
    return store


def _drive(engine: InferenceEngine) -> tuple[str, KernelResult]:
    session = engine.start_session(SessionMode.GUESS)
    why = ""
    while True:
        ok, why = engine.should_stop(session)
        if ok:
            break
        q = engine.select_question(session)
        assert q is not None
        session = engine.apply_answer(session, q.id, "x")
    return why, engine.result(session)


def test_reference_kernel_drives_consistently_and_deterministically() -> None:
    store = _store()
    engine = InferenceEngine(
        store=store, kernel=ReferenceKernel(), gating=PreconditionGating(), config=EngineConfig()
    )
    why1, result1 = _drive(engine)
    # IG is always 0 -> never conclusive -> stops by exhaustion after asking all attrs.
    assert why1 == "exhausted"
    ids = {c.object_id for c in result1.ranked}
    assert ids == {"o1", "o2", "o3"}
    # Determinism: a second drive is identical (same candidates, same uniform scores).
    why2, result2 = _drive(engine)
    assert why2 == why1
    assert [(c.object_id, c.score) for c in result2.ranked] == [
        (c.object_id, c.score) for c in result1.ranked
    ]
