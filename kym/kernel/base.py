from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class BeliefState(ABC):  # noqa: B024
    """Opaque to the engine. Only the owning kernel interprets its contents.

    No abstract methods: this is a nominal marker supertype, not a behavioral
    contract. Each kernel defines its own concrete subclass. Deliberately
    instantiable as a bare marker (e.g. in tests) — the ABC exists for typing,
    not to force subclass structure. See architecture.md section 4.
    """


@dataclass(frozen=True)
class Candidate:
    """A single ranked candidate. Score semantics are kernel-defined."""

    object_id: str
    score: float


@dataclass(frozen=True)
class KernelResult:
    """The kernel's answer to 'what do you believe right now'."""

    ranked: list[Candidate]
    is_normalized: bool
    meta: dict[str, Any]


class InferenceKernel(ABC):
    """The kernel seam: the only methods the engine ever calls, over an
    opaque BeliefState. See architecture.md section 4.

    No parameterize()/KernelParams: turning stored counts into whatever a
    kernel's math needs is internal to each kernel and never crosses this
    seam.
    """

    @abstractmethod
    def init_belief(self, candidates: set[str], priors: dict[str, float]) -> BeliefState:
        """Construct the initial belief over `candidates` from their priors."""

    @abstractmethod
    def update(self, belief: BeliefState, attribute_id: str, answer: str) -> BeliefState:
        """Return a new belief reflecting `answer` to `attribute_id`."""

    @abstractmethod
    def information_gain(self, attribute_id: str, belief: BeliefState) -> float:
        """Expected value of asking about `attribute_id` given `belief`."""

    @abstractmethod
    def result(self, belief: BeliefState) -> KernelResult:
        """Summarize `belief` as a ranked, callable-facing result."""

    @abstractmethod
    def is_conclusive(self, belief: BeliefState) -> tuple[bool, str]:
        """Whether the belief alone is conclusive, and why (belief-based
        stop only -- exhaustion is judged by the engine, not the kernel).
        """

    @abstractmethod
    def advise_pruning(self, belief: BeliefState) -> set[str] | None:
        """Candidate ids safe to drop from consideration, or None to prune nothing."""

    @abstractmethod
    def summarize(self, belief: BeliefState) -> dict[str, Any]:
        """Serialize an opaque belief into a plain dict, for debug/ only."""
