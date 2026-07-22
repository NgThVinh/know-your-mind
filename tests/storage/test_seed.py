import pytest

from kym.storage.seed import SeedRecord, SeedSource


def test_seed_record_defaults() -> None:
    record = SeedRecord(object_id="o1", attribute_id="a1", value="yes")
    assert record.weight is None
    assert record.obs_id is None


def test_seed_source_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        SeedSource()  # type: ignore[abstract]
