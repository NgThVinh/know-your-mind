"""Non-diagnostic, user-facing copy. Pure string builders — no I/O. Every
user-facing message in the app is produced here."""

from kym.kernel.base import Candidate

DISCLAIMER: str = (
    "This tool provides general information only. It is NOT a diagnosis and NOT a "
    "substitute for professional medical care. If you are worried about your health, "
    "please contact a qualified clinician."
)


def escalation_message(flag_label: str) -> str:
    """Urgent, unambiguous escalation copy naming the reported red-flag symptom."""
    return (
        f"Your answer about {flag_label} may indicate a medical emergency. "
        "Please seek emergency care now — call your local emergency number or go to the "
        "nearest emergency department. This tool cannot help further, and this is not a "
        "diagnosis."
    )


def format_differential(ranked: list[Candidate], display_names: dict[str, str], k: int = 3) -> str:
    """Render the top-k conditions as a framed, non-diagnostic differential."""
    lines = [
        "Based on your answers, here are some possibilities to discuss with a clinician "
        "— this is NOT a diagnosis:",
    ]
    for i, cand in enumerate(ranked[:k], 1):
        name = display_names.get(cand.object_id, cand.object_id)
        lines.append(f"  {i}. {name}  (relative likelihood {cand.score:.0%})")
    lines.append(
        "Seek care promptly if symptoms are severe, rapidly worsening, or you are "
        f"concerned. {DISCLAIMER}"
    )
    return "\n".join(lines)
