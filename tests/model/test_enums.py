from kym.model.enums import AttributeKind, CellState


def test_attribute_kind_members() -> None:
    assert {member.name for member in AttributeKind} == {"OBJECTIVE", "EXPERIENTIAL"}


def test_cell_state_members() -> None:
    assert {member.name for member in CellState} == {
        "OBSERVED",
        "NOT_APPLICABLE",
        "UNOBSERVED",
    }
