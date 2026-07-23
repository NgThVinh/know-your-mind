from kyh_debug.gating_explain import UnmetClause, explain_gating
from kym.model.attribute import Attribute
from kym.model.predicate import Predicate


def test_no_precondition_is_always_eligible() -> None:
    attribute = Attribute(id="cough", value_space=["yes", "no"])

    assert explain_gating(attribute, {}) == []


def test_unmet_single_clause_reports_expected_and_actual() -> None:
    attribute = Attribute(
        id="E_167",
        value_space=["yes", "no"],
        precondition=Predicate(clauses=[("SEX", {"F"})]),
    )

    result = explain_gating(attribute, {"SEX": "M"})

    assert result == [UnmetClause(attribute_id="SEX", expected=["F"], actual="M")]


def test_unmet_clause_not_yet_answered_reports_actual_as_none() -> None:
    attribute = Attribute(
        id="E_167",
        value_space=["yes", "no"],
        precondition=Predicate(clauses=[("SEX", {"F"})]),
    )

    result = explain_gating(attribute, {})

    assert result == [UnmetClause(attribute_id="SEX", expected=["F"], actual=None)]


def test_multi_clause_precondition_reports_only_unmet_clauses() -> None:
    attribute = Attribute(
        id="antecedent_1",
        value_space=["yes", "no"],
        precondition=Predicate(clauses=[("SEX", {"F"}), ("cough", {"yes", "probably_yes"})]),
    )

    result = explain_gating(attribute, {"SEX": "F"})

    assert result == [
        UnmetClause(attribute_id="cough", expected=["probably_yes", "yes"], actual=None)
    ]


def test_all_clauses_satisfied_is_eligible() -> None:
    attribute = Attribute(
        id="antecedent_1",
        value_space=["yes", "no"],
        precondition=Predicate(clauses=[("SEX", {"F"}), ("cough", {"yes", "probably_yes"})]),
    )

    result = explain_gating(attribute, {"SEX": "F", "cough": "yes"})

    assert result == []
