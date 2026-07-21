from dataclasses import dataclass, field

from kym.kernel.base import BeliefState
from kym.model.enums import SessionMode


@dataclass
class Session:
    """The mutable-by-construction, immutable-by-convention state of one engine session.

    The engine treats a Session as logically immutable: `apply_answer` returns
    a fresh Session rather than mutating this one (determinism, no hidden
    state -- CLAUDE.md). `belief` is OPAQUE: the engine never reads inside it;
    it only passes it back to the kernel. See architecture.md section 5.
    """

    mode: SessionMode
    belief: BeliefState
    answers: dict[str, str] = field(default_factory=dict)
    asked: set[str] = field(default_factory=set)
    live: set[str] = field(default_factory=set)
