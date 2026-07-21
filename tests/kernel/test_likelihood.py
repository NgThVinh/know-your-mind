import pytest

from kym.kernel.likelihood import SoftLikelihood

_BINARY_TABLE = {
    ("yes", "yes"): 0.85,
    ("yes", "probably_yes"): 0.65,
    ("yes", "unknown"): 1.0,
    ("yes", "probably_no"): 0.35,
    ("yes", "no"): 0.15,
    ("no", "yes"): 0.15,
    ("no", "probably_yes"): 0.35,
    ("no", "unknown"): 1.0,
    ("no", "probably_no"): 0.65,
    ("no", "no"): 0.85,
    ("not_applicable", "yes"): 0.15,
    ("not_applicable", "probably_yes"): 0.15,
    ("not_applicable", "unknown"): 1.0,
    ("not_applicable", "probably_no"): 0.15,
    ("not_applicable", "no"): 0.15,
}


@pytest.mark.parametrize(("stored_value", "answer", "expected"), [
    (sv, a, e) for (sv, a), e in _BINARY_TABLE.items()
])
def test_soft_likelihood_binary_truth_table(
    stored_value: str, answer: str, expected: float
) -> None:
    likelihood = SoftLikelihood()
    assert likelihood.likelihood(stored_value, answer) == expected


def test_soft_likelihood_categorical_match() -> None:
    likelihood = SoftLikelihood()
    assert likelihood.likelihood("red", "red") == 0.85


def test_soft_likelihood_categorical_mismatch() -> None:
    likelihood = SoftLikelihood()
    assert likelihood.likelihood("red", "blue") == 0.15


def test_soft_likelihood_categorical_unknown() -> None:
    likelihood = SoftLikelihood()
    assert likelihood.likelihood("red", "unknown") == 1.0
