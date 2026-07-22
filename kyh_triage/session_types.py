"""Shared value types for the triage app (kept separate to avoid an import
cycle between redflags.py and triage.py)."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    """A single question put to the user: an id, a human prompt, and its answers."""

    id: str
    prompt: str
    value_space: list[str]


AnswerFn = Callable[[Question], str]
