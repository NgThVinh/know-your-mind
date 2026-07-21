from kym.model.enums import AttributeKind, CellState, OutcomeStatus


def test_attribute_kind_members() -> None:
    assert {member.name for member in AttributeKind} == {"OBJECTIVE", "EXPERIENTIAL"}


def test_cell_state_members() -> None:
    assert {member.name for member in CellState} == {
        "OBSERVED",
        "NOT_APPLICABLE",
        "UNOBSERVED",
    }


def test_outcome_status_members() -> None:
    assert {member.name for member in OutcomeStatus} == {
        "CONFIRMED",
        "CORRECTED",
        "ACCEPTED",
        "ABANDONED",
    }
