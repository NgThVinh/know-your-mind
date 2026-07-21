import pytest

from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.model.prior import Prior
from kym.storage.memory import InMemoryStore


def _engine(store: InMemoryStore, config: EngineConfig | None = None) -> InferenceEngine:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=config or EngineConfig()
    )


def _store() -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [
        Attribute(id="splits", value_space=["yes", "no"]),
        Attribute(id="uniform", value_space=["yes", "no"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    store.put_cell("o1", "splits", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"]))
    store.put_cell("o2", "splits", Cell({"yes": 1.0, "no": 9.0}, value_space=["yes", "no"]))
    store.put_cell("o1", "uniform", Cell({"yes": 5.0, "no": 5.0}, value_space=["yes", "no"]))
    store.put_cell("o2", "uniform", Cell({"yes": 5.0, "no": 5.0}, value_space=["yes", "no"]))
    return store


def test_start_session_builds_candidate_set_from_all_objects() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    assert session.live == {"o1", "o2"}
    assert session.mode is SessionMode.GUESS


def test_start_session_candidate_filter_restricts_candidates() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS, candidate_filter={"o1"})
    assert session.live == {"o1"}


def test_start_session_candidate_filter_rejects_unknown_id() -> None:
    engine = _engine(_store())
    with pytest.raises(ValueError, match="candidate_filter"):
        engine.start_session(SessionMode.GUESS, candidate_filter={"nope"})


def test_start_session_prior_override_takes_precedence() -> None:
    # Override o1's prior weight via a Prior in the store.
    store_with_priors = InMemoryStore(
        objects=[Object(id="o1"), Object(id="o2")],
        attributes=[Attribute(id="splits", value_space=["yes", "no"])],
        priors={"o1": Prior(object_id="o1", weight=9.0)},
    )
    store_with_priors.put_cell(
        "o1", "splits", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"])
    )
    store_with_priors.put_cell(
        "o2", "splits", Cell({"yes": 1.0, "no": 9.0}, value_space=["yes", "no"])
    )
    engine = _engine(store_with_priors)
    session = engine.start_session(SessionMode.GUESS)
    result = engine.result(session)
    scores = {c.object_id: c.score for c in result.ranked}
    assert scores["o1"] == pytest.approx(0.9)
    assert scores["o2"] == pytest.approx(0.1)


def test_start_session_falls_back_to_object_prior_weight() -> None:
    # No Prior overrides: both objects use Object.prior_weight=1.0 -> uniform.
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    scores = {c.object_id: c.score for c in engine.result(session).ranked}
    assert scores["o1"] == pytest.approx(0.5)
    assert scores["o2"] == pytest.approx(0.5)


def test_eligible_attributes_excludes_asked_and_respects_gating() -> None:
    # Two attributes: "plain" (no precondition) and "gated" (needs gate=open).
    # "gate" itself is an attribute the user answers to unlock "gated".
    gate = Attribute(id="gate", value_space=["open", "closed"])
    gated = Attribute(
        id="gated", value_space=["a", "b"], precondition=Predicate([("gate", {"open"})])
    )
    plain = Attribute(id="plain", value_space=["a", "b"])
    store = InMemoryStore(
        objects=[Object(id="o1")],
        attributes=[plain, gate, gated],
    )
    engine = _engine(store)
    session = engine.start_session(SessionMode.GUESS)

    # At start: "plain" and "gate" eligible; "gated" blocked (gate unanswered).
    assert {a.id for a in engine.eligible_attributes(session)} == {"plain", "gate"}

    # After answering "plain": it's now asked (excluded); "gate" still eligible,
    # "gated" still blocked.
    session2 = engine.apply_answer(session, "plain", "a")
    assert {a.id for a in engine.eligible_attributes(session2)} == {"gate"}


def test_gating_unblocks_after_precondition_answered() -> None:
    gate = Attribute(id="gate", value_space=["open", "closed"])
    gated = Attribute(
        id="gated", value_space=["a", "b"], precondition=Predicate([("gate", {"open"})])
    )
    store = InMemoryStore(objects=[Object(id="o1")], attributes=[gate, gated])
    engine = _engine(store)
    session = engine.start_session(SessionMode.GUESS)
    assert "gated" not in {a.id for a in engine.eligible_attributes(session)}
    session2 = engine.apply_answer(session, "gate", "open")
    assert "gated" in {a.id for a in engine.eligible_attributes(session2)}


def test_select_question_picks_max_information_gain_attribute() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    question = engine.select_question(session)
    assert question is not None
    assert question.id == "splits"  # "splits" discriminates; "uniform" has IG ~0


def test_select_question_none_when_no_eligible() -> None:
    store = _store()
    # Make both attributes already-asked by seeding an asked session indirectly:
    engine = _engine(store)
    session = engine.start_session(SessionMode.GUESS)
    session = engine.apply_answer(session, "splits", "yes")
    session = engine.apply_answer(session, "uniform", "yes")
    assert engine.select_question(session) is None


def test_apply_answer_returns_new_session_and_does_not_mutate_input() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    before_belief = session.belief
    before_answers = dict(session.answers)
    session2 = engine.apply_answer(session, "splits", "yes")
    assert session2 is not session
    assert session.belief is before_belief  # input belief unchanged
    assert session.answers == before_answers  # input answers unchanged
    assert session2.answers == {"splits": "yes"}
    assert session2.asked == {"splits"}


def test_should_stop_false_at_start() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    ok, why = engine.should_stop(session)
    assert ok is False
    assert why == ""


def test_should_stop_exhausted_when_all_attributes_asked() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    session = engine.apply_answer(session, "splits", "yes")
    session = engine.apply_answer(session, "uniform", "yes")
    ok, why = engine.should_stop(session)
    assert ok is True
    assert why == "exhausted"


def test_should_stop_max_questions() -> None:
    # Use a store where all cells are uniform: belief never moves,
    # so is_conclusive can never fire regardless of the kernel's threshold.
    # Two attributes: after answering one, the second is still eligible, so
    # "exhausted" cannot fire — only "max_questions" can.
    store = InMemoryStore(
        objects=[Object(id="o1"), Object(id="o2")],
        attributes=[
            Attribute(id="uniform1", value_space=["yes", "no"]),
            Attribute(id="uniform2", value_space=["yes", "no"]),
        ],
    )
    for obj in ("o1", "o2"):
        for attr in ("uniform1", "uniform2"):
            store.put_cell(obj, attr, Cell({"yes": 5.0, "no": 5.0}, value_space=["yes", "no"]))
    engine = _engine(store, EngineConfig(max_questions=1))
    session = engine.start_session(SessionMode.GUESS)
    session = engine.apply_answer(session, "uniform1", "yes")
    ok, why = engine.should_stop(session)
    assert ok is True
    assert why == "max_questions"


def test_full_session_loop_converges_to_correct_object() -> None:
    engine = _engine(_store())
    session = engine.start_session(SessionMode.GUESS)
    # Drive the loop: ask the best question, answer it, repeat until stop.
    max_iters = 10
    for _ in range(max_iters):
        ok, _why = engine.should_stop(session)
        if ok:
            break
        question = engine.select_question(session)
        if question is None:
            break
        # Answer "yes" for every question — favors o1 (9:1 mass on "splits").
        answer = "yes"
        session = engine.apply_answer(session, question.id, answer)
    result = engine.result(session)
    assert result.ranked[0].object_id == "o1"


def test_determinism_two_identical_sessions_match() -> None:
    engine = _engine(_store())
    s1 = engine.start_session(SessionMode.GUESS)
    s2 = engine.start_session(SessionMode.GUESS)
    s1 = engine.apply_answer(s1, "splits", "yes")
    s2 = engine.apply_answer(s2, "splits", "yes")
    r1 = {c.object_id: c.score for c in engine.result(s1).ranked}
    r2 = {c.object_id: c.score for c in engine.result(s2).ranked}
    assert r1 == r2
