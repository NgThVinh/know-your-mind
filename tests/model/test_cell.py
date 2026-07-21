from kym.model.cell import Cell
from kym.model.enums import CellState


def test_mean_of_missing_value_within_value_space_is_smoothed() -> None:
    cell = Cell({"a": 3.0}, value_space=["a", "b"])
    # (3+1)/(3+2) = 4/5, (0+1)/(3+2) = 1/5  [brief comment had typo: N=3, not 4]
    assert cell.mean("a") == 4 / 5
    assert cell.mean("b") == 1 / 5


def test_mean_of_value_outside_value_space_is_zero() -> None:
    cell = Cell({"yes": 3.0}, value_space=["yes", "no"])
    assert cell.mean("not_applicable") == 0.0


def test_mean_empty_cell_is_uniform_not_zero() -> None:
    cell = Cell(value_space=["yes", "no", "not_applicable"])
    assert cell.mean("yes") == 1 / 3
    assert cell.mean("no") == 1 / 3
    assert cell.mean("not_applicable") == 1 / 3


def test_mean_smoothing_vanishes_with_more_evidence() -> None:
    cell = Cell({"yes": 47.0, "no": 3.0}, value_space=["yes", "no", "not_applicable"])
    assert cell.mean("yes") == 48 / 53


def test_confidence_is_total_observed_count_excluding_alpha() -> None:
    assert Cell({"a": 3.0, "b": 1.0}, value_space=["a", "b"]).confidence() == 4.0
    assert Cell(value_space=["a", "b"]).confidence() == 0.0


def test_state_empty_is_unobserved() -> None:
    assert Cell(value_space=["a", "b"]).state() is CellState.UNOBSERVED


def test_state_low_total_is_unobserved() -> None:
    assert Cell({"a": 0.5}, value_space=["a", "b"]).state() is CellState.UNOBSERVED


def test_state_real_mass_is_observed() -> None:
    assert Cell({"a": 3.0, "b": 1.0}, value_space=["a", "b"]).state() is CellState.OBSERVED


def test_state_na_dominance_checked_first() -> None:
    cell = Cell(
        {"not_applicable": 5.0, "a": 1.0}, value_space=["a", "b", "not_applicable"]
    )
    assert cell.state() is CellState.NOT_APPLICABLE


def test_state_na_minority_is_observed() -> None:
    cell = Cell(
        {"a": 5.0, "not_applicable": 1.0}, value_space=["a", "b", "not_applicable"]
    )
    assert cell.state() is CellState.OBSERVED


def test_state_na_check_is_zero_for_attribute_without_na_in_value_space() -> None:
    # NA-dominance check must not misfire when value_space has no not_applicable slot.
    cell = Cell({"a": 3.0}, value_space=["a", "b"])
    assert cell.mean("not_applicable") == 0.0
    assert cell.state() is CellState.OBSERVED
