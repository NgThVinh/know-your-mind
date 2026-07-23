import pytest

from kym_kernels.noisy_or.inference import variational_update
from kym_kernels.noisy_or.information_gain import expected_information_gain
from kym_kernels.noisy_or.params import NoisyORParams


def _toy_params() -> NoisyORParams:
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


def test_information_gain_is_non_negative_and_matches_reference() -> None:
    params = _toy_params()
    current, _ = variational_update(
        params,
        evidence_pos=frozenset({"fever"}),
        evidence_neg=frozenset(),
        max_iter=500,
        tol=1e-9,
    )

    ig = expected_information_gain(
        params,
        current,
        evidence_pos=frozenset({"fever"}),
        evidence_neg=frozenset(),
        attribute_id="runny_nose",
        max_iter=500,
        tol=1e-9,
    )

    assert ig >= 0.0
    assert ig == pytest.approx(0.159747, abs=1e-3)


def test_information_gain_ranks_informative_above_uninformative() -> None:
    params = NoisyORParams(
        q={
            ("flu", "fever"): 0.7,
            ("dengue", "fever"): 0.7,
            ("flu", "runny_nose"): 0.8,
            ("flu", "unrelated"): 0.001,
            ("dengue", "unrelated"): 0.001,
        },
        leak={"fever": 0.05, "runny_nose": 0.02, "unrelated": 0.5},
        prior={"flu": 0.1, "dengue": 0.02},
        parents={
            "fever": frozenset({"flu", "dengue"}),
            "runny_nose": frozenset({"flu"}),
            "unrelated": frozenset({"flu", "dengue"}),
        },
    )
    current, _ = variational_update(
        params,
        evidence_pos=frozenset({"fever"}),
        evidence_neg=frozenset(),
        max_iter=500,
        tol=1e-9,
    )

    ig_runny_nose = expected_information_gain(
        params,
        current,
        evidence_pos=frozenset({"fever"}),
        evidence_neg=frozenset(),
        attribute_id="runny_nose",
        max_iter=500,
        tol=1e-9,
    )
    ig_unrelated = expected_information_gain(
        params,
        current,
        evidence_pos=frozenset({"fever"}),
        evidence_neg=frozenset(),
        attribute_id="unrelated",
        max_iter=500,
        tol=1e-9,
    )

    assert ig_runny_nose > ig_unrelated
    assert ig_unrelated == pytest.approx(0.0, abs=1e-5)
