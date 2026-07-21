from kym.engine.session import Session
from kym.kernel.base import BeliefState
from kym.model.enums import SessionMode


class _MarkerBelief(BeliefState):
    pass


def test_session_defaults() -> None:
    session = Session(mode=SessionMode.GUESS, belief=_MarkerBelief())
    assert session.mode is SessionMode.GUESS
    assert session.answers == {}
    assert session.asked == set()
    assert session.live == set()
