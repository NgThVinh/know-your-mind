from kyh_triage import framing
from kym.kernel.base import Candidate


def test_disclaimer_is_non_diagnostic() -> None:
    assert "not a diagnosis" in framing.DISCLAIMER.lower()


def test_escalation_message_says_seek_emergency_care() -> None:
    msg = framing.escalation_message("severe chest pain").lower()
    assert "seek emergency care" in msg
    assert "severe chest pain" in msg


def test_differential_is_framed_non_diagnostically_and_names_conditions() -> None:
    ranked = [
        Candidate(object_id="common_cold", score=0.72),
        Candidate(object_id="influenza", score=0.18),
    ]
    text = framing.format_differential(
        ranked, {"common_cold": "Common cold", "influenza": "Influenza (flu)"}
    )
    assert "not a diagnosis" in text.lower()
    assert "Common cold" in text
