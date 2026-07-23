import pytest

from kym_kernels.noisy_or.inference import variational_update
from kym_kernels.noisy_or.params import NoisyORParams


def _toy_params() -> NoisyORParams:
    """flu and dengue both cause fever; only flu causes runny_nose."""
    return NoisyORParams(
        q={
            ("flu", "fever"): 0.7,
            ("dengue", "fever"): 0.7,
            ("flu", "runny_nose"): 0.8,
        },
        leak={"fever": 0.05, "runny_nose": 0.02},
        prior={"flu": 0.1, "dengue": 0.02},
        parents={"fever": frozenset({"flu", "dengue"}), "runny_nose": frozenset({"flu"})},
    )


def test_variational_update_converges_on_fever_only() -> None:
    marginals, last_delta = variational_update(
        _toy_params(),
        evidence_pos=frozenset({"fever"}),
        evidence_neg=frozenset(),
        max_iter=500,
        tol=1e-9,
    )

    assert marginals["flu"] == pytest.approx(0.219898, abs=1e-4)
    assert marginals["dengue"] == pytest.approx(0.049226, abs=1e-4)
    assert last_delta < 1e-9


def test_variational_update_explaining_away() -> None:
    """The acid test (docs/noisy-or-kernel-spec.md sec 2.4, 4, 11 step 4): confirming a
    flu-specific symptom must measurably LOWER dengue's marginal, even though dengue was
    never asked about directly. If this fails, the inference is wrong."""
    params = _toy_params()

    after_fever_only, _ = variational_update(
        params,
        evidence_pos=frozenset({"fever"}),
        evidence_neg=frozenset(),
        max_iter=500,
        tol=1e-9,
    )
    after_fever_and_runny_nose, _ = variational_update(
        params,
        evidence_pos=frozenset({"fever", "runny_nose"}),
        evidence_neg=frozenset(),
        max_iter=500,
        tol=1e-9,
    )

    assert after_fever_and_runny_nose["flu"] > after_fever_only["flu"]  # flu rises (confirmed)
    assert after_fever_and_runny_nose["dengue"] < after_fever_only["dengue"]  # dengue drops
    assert after_fever_and_runny_nose["dengue"] == pytest.approx(0.040953, abs=1e-4)


def test_variational_update_handles_negative_evidence() -> None:
    """A confirmed-absent symptom should lower the marginal of diseases connected to it."""
    params = _toy_params()

    after_fever_only, _ = variational_update(
        params,
        evidence_pos=frozenset({"fever"}),
        evidence_neg=frozenset(),
        max_iter=500,
        tol=1e-9,
    )
    after_fever_no_runny_nose, _ = variational_update(
        params,
        evidence_pos=frozenset({"fever"}),
        evidence_neg=frozenset({"runny_nose"}),
        max_iter=500,
        tol=1e-9,
    )

    assert after_fever_no_runny_nose["flu"] < after_fever_only["flu"]
    assert after_fever_no_runny_nose["flu"] == pytest.approx(0.076487, abs=1e-4)


def test_variational_update_no_evidence_stays_at_prior() -> None:
    marginals, last_delta = variational_update(
        _toy_params(),
        evidence_pos=frozenset(),
        evidence_neg=frozenset(),
        max_iter=500,
        tol=1e-9,
    )

    assert marginals["flu"] == pytest.approx(0.1, abs=1e-9)
    assert marginals["dengue"] == pytest.approx(0.02, abs=1e-9)
    assert last_delta == 0.0
