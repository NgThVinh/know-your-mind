from kym.model.predicate import AnswerEquals


def test_answer_equals_holds_on_match() -> None:
    assert AnswerEquals("color", "red").holds({"color": "red"}) is True


def test_answer_equals_fails_on_mismatch() -> None:
    assert AnswerEquals("color", "red").holds({"color": "blue"}) is False


def test_answer_equals_fails_when_absent() -> None:
    assert AnswerEquals("color", "red").holds({}) is False
