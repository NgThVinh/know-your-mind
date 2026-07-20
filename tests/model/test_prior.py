from kym.model.prior import Prior


def test_prior_defaults() -> None:
    p = Prior(object_id="o1")
    assert p.weight == 1.0
    assert p.strata is None


def test_prior_equality_is_value_based() -> None:
    assert Prior(object_id="o1") == Prior(object_id="o1")
