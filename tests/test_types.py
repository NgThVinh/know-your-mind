import pytest

from kym.model.enums import OutcomeStatus
from kym.types import SessionOutcome


def test_confirmed_requires_target_object_id() -> None:
    with pytest.raises(ValueError, match="target_object_id"):
        SessionOutcome(status=OutcomeStatus.CONFIRMED)


def test_corrected_requires_target_object_id() -> None:
    with pytest.raises(ValueError, match="target_object_id"):
        SessionOutcome(status=OutcomeStatus.CORRECTED)


def test_accepted_requires_target_object_id() -> None:
    with pytest.raises(ValueError, match="target_object_id"):
        SessionOutcome(status=OutcomeStatus.ACCEPTED)


def test_abandoned_does_not_require_target_object_id() -> None:
    outcome = SessionOutcome(status=OutcomeStatus.ABANDONED)
    assert outcome.target_object_id is None


def test_confirmed_with_target_object_id_constructs() -> None:
    outcome = SessionOutcome(status=OutcomeStatus.CONFIRMED, target_object_id="o1")
    assert outcome.target_object_id == "o1"


def test_corrected_with_target_object_id_constructs() -> None:
    outcome = SessionOutcome(status=OutcomeStatus.CORRECTED, target_object_id="o2")
    assert outcome.target_object_id == "o2"


def test_accepted_with_target_object_id_constructs() -> None:
    outcome = SessionOutcome(status=OutcomeStatus.ACCEPTED, target_object_id="o3")
    assert outcome.target_object_id == "o3"
