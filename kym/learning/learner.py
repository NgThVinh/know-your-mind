from kym.config import LearnerConfig
from kym.engine.session import Session
from kym.learning.policy import LearningPolicy
from kym.model.enums import OutcomeStatus
from kym.model.provenance import Provenance
from kym.storage.base import KnowledgeStore
from kym.storage.seed import SeedSource
from kym.types import SessionOutcome


class Learner:
    """Additive, provenance-tracked learning over a KnowledgeStore.

    No kernel: record_session reads only session.answers (a plain dict) and
    the caller-supplied outcome.target_object_id, never session.belief
    (invariant 1). See architecture.md section 6.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        policy: LearningPolicy,
        config: LearnerConfig,
    ) -> None:
        self._store = store
        self._policy = policy
        self._config = config

    def update_cell(  # noqa: PLR0913
        self,
        object_id: str,
        attribute_id: str,
        value: str,
        weight: float,
        source: str,
        obs_id: str | None = None,
    ) -> None:
        cell = self._store.get_cell(object_id, attribute_id)
        if obs_id is not None and any(p.obs_id == obs_id for p in cell.provenance):
            return
        attribute = self._store.get_attribute(attribute_id)
        if not self._policy.may_write(cell, attribute, source):
            return
        counts = {v: c * attribute.gamma for v, c in cell.counts.items()}
        counts[value] = counts.get(value, 0.0) + weight
        provenance = [
            *cell.provenance,
            Provenance(source=source, value=value, weight=weight, obs_id=obs_id),
        ]
        cell.counts = counts
        cell.provenance = provenance
        self._store.put_cell(object_id, attribute_id, cell)

    def seed(self, source: SeedSource, default_weight: float = 1.0) -> None:
        for r in source.iter_records():
            self.update_cell(
                r.object_id,
                r.attribute_id,
                r.value,
                weight=r.weight if r.weight is not None else default_weight,
                source=source.source_tag,
                obs_id=r.obs_id,
            )

    def record_session(self, session: Session, outcome: SessionOutcome) -> None:
        if outcome.status is OutcomeStatus.ABANDONED:
            return
        assert outcome.target_object_id is not None  # noqa: S101 — guaranteed by SessionOutcome.__post_init__
        for attribute_id, answer in session.answers.items():
            self.update_cell(
                outcome.target_object_id,
                attribute_id,
                answer,
                weight=1.0,
                source="gameplay",
                obs_id=f"session:{id(session)}:{attribute_id}",
            )

    def retract_source(self, source: str) -> None:
        for obj in self._store.list_objects():
            for attribute in self._store.list_attributes():
                cell = self._store.get_cell(obj.id, attribute.id)
                matching = [p for p in cell.provenance if p.source == source]
                if not matching:
                    continue
                total = len(cell.provenance)
                counts = dict(cell.counts)
                for i, entry in enumerate(cell.provenance):
                    if entry.source != source:
                        continue
                    effective = entry.weight * (attribute.gamma ** (total - 1 - i))
                    counts[entry.value] = counts.get(entry.value, 0.0) - effective
                cell.counts = counts
                cell.provenance = [p for p in cell.provenance if p.source != source]
                self._store.put_cell(obj.id, attribute.id, cell)
