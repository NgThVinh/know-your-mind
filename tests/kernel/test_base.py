from dataclasses import FrozenInstanceError

import pytest

from kym.kernel.base import BeliefState, Candidate, InferenceKernel, KernelResult


def test_inference_kernel_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        InferenceKernel()  # type: ignore[abstract]


def test_belief_state_concrete_subclass_is_instantiable() -> None:
    class TrivialBelief(BeliefState):
        pass

    belief = TrivialBelief()
    assert isinstance(belief, BeliefState)


def test_candidate_construction_and_value_equality() -> None:
    a = Candidate(object_id="o1", score=0.75)
    b = Candidate(object_id="o1", score=0.75)
    assert a == b
    assert a.object_id == "o1"
    assert a.score == 0.75


def test_candidate_is_frozen() -> None:
    candidate = Candidate(object_id="o1", score=0.5)
    with pytest.raises(FrozenInstanceError):
        candidate.score = 0.9  # type: ignore[misc]


def test_kernel_result_construction_and_value_equality() -> None:
    ranked = [Candidate(object_id="o1", score=0.9), Candidate(object_id="o2", score=0.1)]
    a = KernelResult(ranked=ranked, is_normalized=True, meta={})
    b = KernelResult(ranked=ranked, is_normalized=True, meta={})
    assert a == b
    assert a.ranked == ranked
    assert a.is_normalized is True
    assert a.meta == {}
