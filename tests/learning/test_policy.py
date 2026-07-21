from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import AttributeKind
from kym.model.provenance import Provenance


def test_no_lock_no_kind_restriction_always_writable() -> None:
    policy = LearningPolicy()
    cell = Cell(value_space=["yes", "no"])
    attribute = Attribute(id="a1", value_space=["yes", "no"])
    assert policy.may_write(cell, attribute, source="gameplay") is True


def test_locked_source_blocks_other_sources() -> None:
    policy = LearningPolicy(locked_sources={"SEED:hpo"})
    cell = Cell(
        value_space=["yes", "no"],
        provenance=[Provenance(source="SEED:hpo", value="yes", weight=10.0)],
    )
    attribute = Attribute(id="a1", value_space=["yes", "no"])
    assert policy.may_write(cell, attribute, source="gameplay") is False


def test_locked_source_can_still_write_its_own_cell() -> None:
    policy = LearningPolicy(locked_sources={"SEED:hpo"})
    cell = Cell(
        value_space=["yes", "no"],
        provenance=[Provenance(source="SEED:hpo", value="yes", weight=10.0)],
    )
    attribute = Attribute(id="a1", value_space=["yes", "no"])
    assert policy.may_write(cell, attribute, source="SEED:hpo") is True


def test_gameplay_writable_kinds_blocks_excluded_kind() -> None:
    policy = LearningPolicy(gameplay_writable_kinds={AttributeKind.EXPERIENTIAL})
    cell = Cell(value_space=["yes", "no"])
    attribute = Attribute(id="a1", value_space=["yes", "no"], kind=AttributeKind.OBJECTIVE)
    assert policy.may_write(cell, attribute, source="gameplay") is False


def test_gameplay_writable_kinds_allows_included_kind() -> None:
    policy = LearningPolicy(gameplay_writable_kinds={AttributeKind.EXPERIENTIAL})
    cell = Cell(value_space=["yes", "no"])
    attribute = Attribute(id="a1", value_space=["yes", "no"], kind=AttributeKind.EXPERIENTIAL)
    assert policy.may_write(cell, attribute, source="gameplay") is True


def test_locked_source_bypasses_kind_restriction() -> None:
    policy = LearningPolicy(
        locked_sources={"SEED:hpo"}, gameplay_writable_kinds={AttributeKind.EXPERIENTIAL}
    )
    cell = Cell(value_space=["yes", "no"])
    attribute = Attribute(id="a1", value_space=["yes", "no"], kind=AttributeKind.OBJECTIVE)
    assert policy.may_write(cell, attribute, source="SEED:hpo") is True
