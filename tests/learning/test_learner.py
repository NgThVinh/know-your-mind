from collections.abc import Iterable

import pytest

from kym.config import LearnerConfig
from kym.engine.session import Session
from kym.kernel.base import BeliefState
from kym.learning.learner import Learner
from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.enums import OutcomeStatus, SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore
from kym.storage.seed import SeedRecord, SeedSource
from kym.types import SessionOutcome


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


class _MarkerBelief(BeliefState):
    pass


def test_record_session_confirmed_learns_onto_target_object() -> None:
    store = _store()
    learner = _learner(store)
    session = Session(
        mode=SessionMode.GUESS,
        belief=_MarkerBelief(),
        answers={"a1": "yes"},
    )
    outcome = SessionOutcome(status=OutcomeStatus.CONFIRMED, target_object_id="o1")
    learner.record_session(session, outcome)
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 1.0}


def test_record_session_corrected_learns_onto_actual_object() -> None:
    store = _store()
    learner = _learner(store)
    session = Session(
        mode=SessionMode.GUESS,
        belief=_MarkerBelief(),
        answers={"a1": "no"},
    )
    outcome = SessionOutcome(status=OutcomeStatus.CORRECTED, target_object_id="o2")
    learner.record_session(session, outcome)
    assert store.get_cell("o2", "a1").counts == {"no": 1.0}
    assert store.get_cell("o1", "a1").counts == {}


def test_record_session_abandoned_learns_nothing() -> None:
    store = _store()
    learner = _learner(store)
    session = Session(
        mode=SessionMode.GUESS,
        belief=_MarkerBelief(),
        answers={"a1": "yes"},
    )
    outcome = SessionOutcome(status=OutcomeStatus.ABANDONED)
    learner.record_session(session, outcome)
    assert store.get_cell("o1", "a1").counts == {}
    assert store.get_cell("o2", "a1").counts == {}


def test_retract_source_no_decay_subtracts_exact_weight() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=5.0, source="SEED:x", obs_id="s1")
    learner.update_cell("o1", "a1", "no", weight=2.0, source="gameplay", obs_id="s2")
    learner.retract_source("SEED:x")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == pytest.approx({"yes": 0.0, "no": 2.0})
    assert len(cell.provenance) == 1
    assert cell.provenance[0].source == "gameplay"


def test_retract_source_with_decay_subtracts_effective_weight() -> None:
    # gamma=0.5: writes in order A(x,1.0), B(y,1.0), A(x,1.0).
    # Effective contributions at time of retraction (N=3):
    #   entry0 (A,x,1.0): eff = 1.0 * 0.5**(3-1-0) = 0.25
    #   entry1 (B,y,1.0): eff = 1.0 * 0.5**(3-1-1) = 0.5
    #   entry2 (A,x,1.0): eff = 1.0 * 0.5**(3-1-2) = 1.0
    # counts before retract: x = 0.25+1.0 = 1.25, y = 0.5
    # retracting A subtracts entry0's and entry2's effective weights from x:
    #   0.25 + 1.0 = 1.25 -> counts["x"] = 1.25 - 1.25 = 0.0
    # y (from B) must be untouched: 0.5
    store = InMemoryStore(
        objects=[Object(id="o1")],
        attributes=[Attribute(id="a1", value_space=["x", "y"], gamma=0.5)],
    )
    learner = _learner(store)
    learner.update_cell("o1", "a1", "x", weight=1.0, source="A", obs_id="w1")
    learner.update_cell("o1", "a1", "y", weight=1.0, source="B", obs_id="w2")
    learner.update_cell("o1", "a1", "x", weight=1.0, source="A", obs_id="w3")
    learner.retract_source("A")
    cell = store.get_cell("o1", "a1")
    assert cell.counts["x"] == pytest.approx(0.0)
    assert cell.counts["y"] == pytest.approx(0.5)
    assert len(cell.provenance) == 1
    assert cell.provenance[0].source == "B"


def test_record_session_accepted_learns_onto_target_object() -> None:
    store = _store()
    learner = _learner(store)
    session = Session(
        mode=SessionMode.GUESS,
        belief=_MarkerBelief(),
        answers={"a1": "yes"},
    )
    outcome = SessionOutcome(status=OutcomeStatus.ACCEPTED, target_object_id="o1")
    learner.record_session(session, outcome)
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 1.0}


def test_retract_source_skips_cells_with_no_matching_provenance() -> None:
    store = _store()
    learner = _learner(store)
    learner.update_cell("o1", "a1", "yes", weight=1.0, source="gameplay", obs_id="w1")
    learner.retract_source("SEED:nonexistent")
    cell = store.get_cell("o1", "a1")
    assert cell.counts == {"yes": 1.0}


class _FakeSeedSource(SeedSource):
    def __init__(self, records: list[SeedRecord], tag: str = "SEED:fake") -> None:
        self._records = records
        self._tag = tag

    @property
    def source_tag(self) -> str:
        return self._tag

    def iter_records(self) -> Iterable[SeedRecord]:
        return list(self._records)


def test_seed_applies_records_through_update_cell() -> None:
    store = _store()
    learner = _learner(store)
    source = _FakeSeedSource(
        [
            SeedRecord(object_id="o1", attribute_id="a1", value="yes", weight=5.0, obs_id="s:1"),
            SeedRecord(object_id="o2", attribute_id="a1", value="no", obs_id="s:2"),
        ]
    )

    learner.seed(source, default_weight=2.0)

    cell1 = store.get_cell("o1", "a1")
    assert cell1.counts == {"yes": 5.0}
    assert cell1.provenance[0].source == "SEED:fake"
    assert cell1.provenance[0].obs_id == "s:1"
    cell2 = store.get_cell("o2", "a1")
    assert cell2.counts == {"no": 2.0}  # weight=None falls back to default_weight
    assert cell2.provenance[0].source == "SEED:fake"


def test_seed_dedups_on_rerun_like_update_cell() -> None:
    store = _store()
    learner = _learner(store)
    source = _FakeSeedSource(
        [SeedRecord(object_id="o1", attribute_id="a1", value="yes", weight=5.0, obs_id="s:1")]
    )

    learner.seed(source)
    learner.seed(source)  # re-ingest is a no-op, per architecture.md section 10

    assert store.get_cell("o1", "a1").counts == {"yes": 5.0}


def test_seed_then_retract_source_reverses_it() -> None:
    store = _store()
    learner = _learner(store)
    source = _FakeSeedSource(
        [SeedRecord(object_id="o1", attribute_id="a1", value="yes", weight=5.0, obs_id="s:1")]
    )
    learner.seed(source)

    learner.retract_source(source.source_tag)

    assert store.get_cell("o1", "a1").counts == {"yes": 0.0}
