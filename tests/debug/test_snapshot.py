import pytest

from kym.debug.snapshot import cell_to_dict, provenance_to_dict
from kym.model.cell import Cell
from kym.model.provenance import Provenance


def test_provenance_to_dict_extracts_all_fields() -> None:
    p = Provenance(source="gameplay", value="yes", weight=1.0, obs_id="obs1", ts=42.0)
    assert provenance_to_dict(p) == {
        "source": "gameplay",
        "value": "yes",
        "weight": 1.0,
        "obs_id": "obs1",
        "ts": 42.0,
    }


def test_provenance_to_dict_defaults() -> None:
    p = Provenance(source="seed", value="no", weight=2.0)
    d = provenance_to_dict(p)
    assert d["obs_id"] is None
    assert d["ts"] == 0.0


def test_cell_to_dict_unobserved_ignorance_prior() -> None:
    cell = Cell(value_space=["yes", "no"])
    d = cell_to_dict(cell)
    assert d["counts"] == {}
    assert d["mean"] == {"yes": 0.5, "no": 0.5}
    assert d["confidence"] == 0.0
    assert d["state"] == "unobserved"
    assert d["provenance"] == []


def test_cell_to_dict_observed_matches_hand_computed_dirichlet_mean() -> None:
    cell = Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"])
    d = cell_to_dict(cell)
    assert d["counts"] == {"yes": 9.0, "no": 1.0}
    assert d["mean"]["yes"] == pytest.approx(10 / 12)
    assert d["mean"]["no"] == pytest.approx(2 / 12)
    assert d["confidence"] == 10.0
    assert d["state"] == "observed"
    assert d["provenance"] == []


def test_cell_to_dict_includes_provenance_as_plain_dicts() -> None:
    cell = Cell(
        {"yes": 1.0},
        provenance=[Provenance(source="gameplay", value="yes", weight=1.0, obs_id="s1")],
        value_space=["yes", "no"],
    )
    d = cell_to_dict(cell)
    assert d["provenance"] == [
        {"source": "gameplay", "value": "yes", "weight": 1.0, "obs_id": "s1", "ts": 0.0}
    ]
