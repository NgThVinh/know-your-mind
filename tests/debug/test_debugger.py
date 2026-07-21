import json

import pytest

from kym.config import EngineConfig, NaiveBayesConfig
from kym.debug.debugger import Debugger
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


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


def _debugger(store: InMemoryStore) -> Debugger:
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )
    return Debugger(store=store, kernel=kernel, engine=engine)


def test_explain_cell_observed() -> None:
    debugger = _debugger(_store())
    d = debugger.explain_cell("o1", "splits")
    assert d["object_id"] == "o1"
    assert d["attribute_id"] == "splits"
    assert d["counts"] == {"yes": 9.0, "no": 1.0}
    assert d["confidence"] == 10.0
    assert d["state"] == "observed"


def test_explain_cell_unmaterialized_is_ignorance_prior() -> None:
    store = InMemoryStore(
        objects=[Object(id="o1")],
        attributes=[Attribute(id="unasked", value_space=["a", "b"])],
    )
    debugger = _debugger(store)
    d = debugger.explain_cell("o1", "unasked")
    assert d["state"] == "unobserved"
    assert d["mean"] == {"a": 0.5, "b": 0.5}


def test_explain_cell_unknown_attribute_raises_keyerror() -> None:
    debugger = _debugger(_store())
    with pytest.raises(KeyError):
        debugger.explain_cell("o1", "nonexistent")


def test_explain_question_choice_sorted_descending_and_matches_select_question() -> None:
    store = _store()
    debugger = _debugger(store)
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )
    session = engine.start_session(SessionMode.GUESS)
    entries = debugger.explain_question_choice(session)
    assert [e["attribute_id"] for e in entries] == ["splits", "uniform"]
    assert entries[0]["information_gain"] > entries[1]["information_gain"]
    picked = engine.select_question(session)
    assert picked is not None
    assert entries[0]["attribute_id"] == picked.id


def test_explain_question_choice_empty_when_no_eligible_attributes() -> None:
    store = _store()
    debugger = _debugger(store)
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )
    session = engine.start_session(SessionMode.GUESS)
    session = engine.apply_answer(session, "splits", "yes")
    session = engine.apply_answer(session, "uniform", "yes")
    assert debugger.explain_question_choice(session) == []


def test_explain_result_shape_and_evidence_trace_for_top_candidate() -> None:
    store = _store()
    debugger = _debugger(store)
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )
    session = engine.start_session(SessionMode.GUESS)
    session = engine.apply_answer(session, "splits", "yes")  # favors o1 (9:1 mass)

    d = debugger.explain_result(session)
    engine_result = engine.result(session)
    assert d["ranked"] == [
        {"object_id": c.object_id, "score": c.score} for c in engine_result.ranked
    ]
    assert d["is_normalized"] == engine_result.is_normalized
    assert d["meta"] == engine_result.meta
    assert d["answers"] == {"splits": "yes"}
    assert d["ranked"][0]["object_id"] == "o1"
    assert set(d["evidence"].keys()) == {"splits"}
    assert d["evidence"]["splits"] == debugger.explain_cell("o1", "splits")


def test_explain_result_empty_evidence_when_no_live_candidates() -> None:
    store = _store()
    debugger = _debugger(store)
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )
    # Empty candidate set -> init_belief over no objects -> result.ranked is empty.
    session = engine.start_session(SessionMode.GUESS, candidate_filter=set())

    d = debugger.explain_result(session)
    assert d["ranked"] == []
    assert d["evidence"] == {}


def test_snapshot_is_json_serializable_and_matches_kernel_summarize() -> None:
    store = _store()
    debugger = _debugger(store)
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )
    session = engine.start_session(SessionMode.GUESS)
    session = engine.apply_answer(session, "splits", "yes")

    snap = debugger.snapshot(session)
    assert snap["mode"] == "GUESS"
    assert snap["answers"] == {"splits": "yes"}
    assert snap["asked"] == ["splits"]
    assert snap["live"] == ["o1", "o2"]
    assert snap["belief"] == kernel.summarize(session.belief)
    json.dumps(snap)  # must not raise
