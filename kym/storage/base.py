from abc import ABC, abstractmethod
from collections.abc import Iterable

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.model.prior import Prior


class KnowledgeStore(ABC):
    """The storage contract: objects, attributes, cells, priors.

    Stores raw Dirichlet counts, never kernel parameterizations (invariant 3).
    `get_cell` never raises and never returns anything but a Cell: an absent
    cell reads back as a fresh ignorance-prior Cell() (invariant 5). Schema
    lookups (`get_object`/`get_attribute`) raise KeyError for an unknown id —
    absence there is an error, unlike cell absence. See architecture.md
    section 3.
    """

    @abstractmethod
    def get_object(self, object_id: str) -> Object:
        """Return the Object for `object_id`. Raises KeyError if unknown."""

    @abstractmethod
    def list_objects(self) -> Iterable[Object]:
        """Return every Object in the store's schema."""

    @abstractmethod
    def get_attribute(self, attribute_id: str) -> Attribute:
        """Return the Attribute for `attribute_id`. Raises KeyError if unknown."""

    @abstractmethod
    def list_attributes(self) -> Iterable[Attribute]:
        """Return every Attribute in the store's schema."""

    @abstractmethod
    def get_cell(self, object_id: str, attribute_id: str) -> Cell:
        """Return the Cell at (object_id, attribute_id).

        Never raises for an absent cell; absence synthesizes the ignorance
        prior (a fresh Cell bound to the attribute's value_space, so its mean
        is uniform, not zero). Raises KeyError if attribute_id is unknown
        (needed to resolve value_space) -- this is schema-lookup error
        behavior, consistent with get_object/get_attribute, and distinct from
        cell absence.
        """

    @abstractmethod
    def put_cell(self, object_id: str, attribute_id: str, cell: Cell) -> None:
        """Materialize (or overwrite) the Cell at (object_id, attribute_id)."""

    @abstractmethod
    def cells_for_attribute(self, attribute_id: str) -> Iterable[tuple[str, Cell]]:
        """Yield (object_id, Cell) for every object in the schema.

        Dense at this boundary: objects with no materialized cell yield the
        ignorance prior, same as get_cell would.
        """

    @abstractmethod
    def get_priors(self) -> dict[str, Prior]:
        """Return the store's object_id -> Prior mapping."""

    @abstractmethod
    def bulk_put(self, cells: Iterable[tuple[str, str, Cell]]) -> None:
        """Materialize many (object_id, attribute_id, Cell) triples at once.

        Raw restore of already-materialized cells (e.g. snapshot reload) —
        NOT the dataset-ingestion path. Dataset ingestion is Learner.seed's
        job (Milestone 1.5), which goes through provenance and the lock
        policy; bulk_put does neither.
        """
