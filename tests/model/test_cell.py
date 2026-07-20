from kym.model.cell import Cell
from kym.model.enums import CellState


def test_mean_of_missing_value_is_zero() -> None:
    assert Cell({"a": 3.0}).mean("zzz") == 0.0


def test_mean_empty_cell_is_zero_no_error() -> None:
    assert Cell().mean("a") == 0.0


def test_mean_is_count_over_total() -> None:
    cell = Cell({"a": 3.0, "b": 1.0})
    assert cell.mean("a") == 0.75
    assert cell.mean("b") == 0.25


def test_confidence_is_total_count() -> None:
    assert Cell({"a": 3.0, "b": 1.0}).confidence() == 4.0
    assert Cell().confidence() == 0.0


def test_state_empty_is_unobserved() -> None:
    assert Cell().state() is CellState.UNOBSERVED


def test_state_low_total_is_unobserved() -> None:
    assert Cell({"a": 0.5}).state() is CellState.UNOBSERVED


def test_state_real_mass_is_observed() -> None:
    assert Cell({"a": 3.0, "b": 1.0}).state() is CellState.OBSERVED


def test_state_na_dominance_checked_first() -> None:
    # NA majority even with otherwise-observable total -> NOT_APPLICABLE
    assert Cell({"not_applicable": 5.0, "a": 1.0}).state() is CellState.NOT_APPLICABLE


def test_state_na_minority_is_observed() -> None:
    assert Cell({"a": 5.0, "not_applicable": 1.0}).state() is CellState.OBSERVED
