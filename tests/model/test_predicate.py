from kym.model.predicate import Predicate


def test_predicate_single_clause_match() -> None:
    pred = Predicate([("color", {"red"})])
    assert pred.evaluate({"color": "red"}) is True


def test_predicate_single_clause_mismatch() -> None:
    pred = Predicate([("color", {"red"})])
    assert pred.evaluate({"color": "blue"}) is False


def test_predicate_clause_unanswered_is_false() -> None:
    pred = Predicate([("color", {"red"})])
    assert pred.evaluate({}) is False


def test_predicate_empty_clauses_always_eligible() -> None:
    pred = Predicate([])
    assert pred.evaluate({}) is True
    assert pred.evaluate({"color": "blue"}) is True


def test_predicate_multi_clause_is_and() -> None:
    pred = Predicate([("category", {"food"}), ("temperature", {"hot", "warm"})])
    assert pred.evaluate({"category": "food", "temperature": "hot"}) is True
    assert pred.evaluate({"category": "food", "temperature": "cold"}) is False
    assert pred.evaluate({"category": "drink", "temperature": "hot"}) is False
