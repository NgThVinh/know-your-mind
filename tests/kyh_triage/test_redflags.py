from kyh_triage.redflags import RED_FLAGS, Escalation, RedFlagScreen
from kyh_triage.session_types import AnswerFn, Question


def _answer_all(value: str) -> AnswerFn:
    def answer(_q: Question) -> str:
        return value

    return answer


def test_all_clear_returns_none() -> None:
    assert RedFlagScreen().run(_answer_all("no")) is None


def test_first_danger_answer_escalates_with_message() -> None:
    result = RedFlagScreen().run(_answer_all("yes"))
    assert isinstance(result, Escalation)
    assert result.triggered_by == RED_FLAGS[0].id
    assert "seek emergency care" in result.message.lower()


def test_asks_in_order_and_stops_at_first_danger() -> None:
    asked: list[str] = []
    target = RED_FLAGS[2].id

    def answer(q: Question) -> str:
        asked.append(q.id)
        return "yes" if q.id == target else "no"

    result = RedFlagScreen().run(answer)
    assert isinstance(result, Escalation)
    assert result.triggered_by == target
    assert asked == [RED_FLAGS[0].id, RED_FLAGS[1].id, RED_FLAGS[2].id]  # stopped, didn't ask more
