from kym.model.provenance import Provenance


def test_provenance_equality_is_value_based() -> None:
    a = Provenance(source="seed", value="yes", weight=1.0)
    b = Provenance(source="seed", value="yes", weight=1.0)
    assert a == b


def test_provenance_defaults() -> None:
    p = Provenance(source="seed", value="yes", weight=1.0)
    assert p.obs_id is None
    assert p.ts == 0.0
