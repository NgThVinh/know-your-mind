from kym.model.object import Object


def test_object_defaults() -> None:
    o = Object(id="dish1")
    assert o.id == "dish1"
    assert o.labels == {}
    assert o.prior_weight == 1.0
