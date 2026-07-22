"""Bulk-ingestion abstraction for dataset seeding. See architecture.md section 10:
seeding is just bulk learning -- a SeedSource yields provenance-tagged count
additions, and Learner.seed applies them through the same update_cell path as
any other write, so seeding inherits dedup, the gamma forgetting rule,
provenance logging, and the lock policy for free."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class SeedRecord:
    """One provenance-tagged count addition. `weight=None` defers to the
    caller's `Learner.seed(default_weight=...)`."""

    object_id: str
    attribute_id: str
    value: str
    weight: float | None = None
    obs_id: str | None = None


class SeedSource(ABC):
    """A streamed source of SeedRecords. `source_tag` is the provenance label
    LearningPolicy.locked_sources checks -- it identifies the source, not each
    record. Use "SEED:<name>"."""

    @property
    @abstractmethod
    def source_tag(self) -> str: ...

    @abstractmethod
    def iter_records(self) -> Iterable[SeedRecord]: ...
