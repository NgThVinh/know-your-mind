import pytest

from kym.config import LearnerConfig
from kym.learning.learner import Learner
from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


def _learner(store: InMemoryStore, policy: LearningPolicy | None = None) -> Learner:
    return Learner(store=store, policy=policy or LearningPolicy(), config=LearnerConfig())


def _store() -> InMemoryStore:
    objects = [Object(id="o1"), Object(id="o2")]
    attributes = [Attribute(id="a1", value_space=["yes", "no"])]
    return InMemoryStore(objects=objects, attributes=attributes)


def test_update_cell_materializes_and_appends_provenance() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay", obs_id="obs1")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 3.0}
    assert len(cell.provenance) == 1
    assert cell.provenance[0].source == "gameplay"
    assert cell.provenance[0].value == "yes"
    assert cell.provenance[0].weight == 3.0
    assert cell.provenance[0].obs_id == "obs1"


def test_update_cell_dedups_repeated_obs_id() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay", obs_id="obs1")
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay", obs_id="obs1")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 3.0}
    assert len(cell.provenance) == 1


def test_update_cell_without_obs_id_never_dedups() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay")
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 6.0}
    assert len(cell.provenance) == 2


def test_update_cell_blocked_by_policy_is_silent_noop() -> None:
    store = _store()
    policy = LearningPolicy(gameplay_writable_kinds=set())
    learner = _learner(store, policy)
    learner.update_cell("o1", "a1", "yes", weight=3.0, source="gameplay")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {}
    assert cell.provenance == []


def test_update_cell_applies_gamma_forgetting() -> None:
    store = InMemoryStore(
        objects=[Object(id="o1")],
        attributes=[Attribute(id="a1", value_space=["yes", "no"], gamma=0.5)],
    )
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=1.0, source="s1")
    learner.update_cell("o1", "a1", "no", weight=1.0, source="s2")
    cell = store.get_cell("o1", "a1")
    # first write: counts={"yes": 1.0}; second write forgets by 0.5 first:
    # {"yes": 0.5}, then adds "no": 1.0 -> {"yes": 0.5, "no": 1.0}
    assert cell.counts == pytest.approx({"yes": 0.5, "no": 1.0})
