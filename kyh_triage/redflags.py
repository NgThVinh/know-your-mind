"""Emergency red-flag pre-screen.

Red flags are a GATE, not evidence: they are not attributes in the store and
never feed the belief. This logic lives wholly in the app; the kym core never
learns the concept of "danger".
"""

from dataclasses import dataclass

from kyh_triage import framing
from kyh_triage.session_types import AnswerFn, Question


@dataclass(frozen=True)
class RedFlag:
    """One emergency screening question. `label` is a short noun phrase for the
    escalation message; `danger_value` is the answer that triggers escalation."""

    id: str
    prompt: str
    label: str
    danger_value: str = "yes"
    value_space: tuple[str, ...] = ("yes", "no")


@dataclass(frozen=True)
class Escalation:
    """Result of a positive red-flag screen: which flag fired and the message."""

    triggered_by: str
    message: str


RED_FLAGS: list[RedFlag] = [
    RedFlag("chest_pain", "Are you having severe chest pain or pressure?", "severe chest pain"),
    RedFlag(
        "difficulty_breathing",
        "Are you having difficulty breathing or shortness of breath?",
        "difficulty breathing",
    ),
    RedFlag(
        "sudden_severe_headache",
        "Did a severe headache begin suddenly (the worst of your life)?",
        "a sudden severe headache",
    ),
    RedFlag(
        "confusion", "Are you confused or is it hard to stay awake?", "confusion or drowsiness"
    ),
    RedFlag(
        "stiff_neck_with_fever",
        "Do you have a stiff neck together with a fever?",
        "a stiff neck with fever",
    ),
    RedFlag("fainting", "Have you fainted or nearly fainted?", "fainting"),
    RedFlag(
        "uncontrolled_bleeding", "Do you have bleeding that will not stop?", "uncontrolled bleeding"
    ),
]


class RedFlagScreen:
    """Runs the fixed red-flag checklist in order, escalating on the first danger answer."""

    def __init__(self, flags: list[RedFlag] | None = None) -> None:
        self._flags = RED_FLAGS if flags is None else flags

    def run(self, answer_fn: AnswerFn) -> Escalation | None:
        for flag in self._flags:
            question = Question(id=flag.id, prompt=flag.prompt, value_space=list(flag.value_space))
            if answer_fn(question) == flag.danger_value:
                return Escalation(
                    triggered_by=flag.id, message=framing.escalation_message(flag.label)
                )
        return None
