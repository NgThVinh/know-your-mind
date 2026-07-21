from kym.config import LearnerConfig
from kym.learning.policy import LearningPolicy
from kym.model.provenance import Provenance
from kym.storage.base import KnowledgeStore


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
