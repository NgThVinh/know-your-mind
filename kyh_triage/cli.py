"""Interactive triage demo. Pinned non-diagnostic disclaimer, emergency
pre-screen with fat-finger confirmation, then belief-driven questioning with a
live top-k view. Pure stdlib. Run: uv run python -m kyh_triage.cli
Pass --full to include the red-flag pre-screen; by default it's skipped so the
demo goes straight to triage."""

import argparse
import sys

from kyh_triage import framing, schema
from kyh_triage.redflags import RED_FLAGS
from kyh_triage.session_types import Question
from kyh_triage.triage import build_engine
from kym.kernel.base import Candidate
from kym.model.enums import SessionMode

_CLEAR = "\033[2J\033[H"
_RED_FLAG_IDS = {f.id for f in RED_FLAGS}
TOP_K = 3

# Red-flag questions stay strictly yes/no (RedFlagScreen compares == danger_value).
_RED_FLAG_SCALE: list[tuple[str, str]] = [("yes", "yes"), ("no", "no")]
# Triage symptom questions offer a graded scale; the middle three map onto
# SoftLikelihood's reserved hedge tokens (kym/kernel/likelihood.py) -- these
# must never appear in an Attribute.value_space (architecture.md section 11),
# only as answer tokens.
_TRIAGE_SCALE: list[tuple[str, str]] = [
    ("yes", "yes"),
    ("probably yes", "probably_yes"),
    ("not sure", "unknown"),
    ("probably no", "probably_no"),
    ("no", "no"),
]


def _header() -> str:
    return f"KNOW-YOUR-HEALTH TRIAGE (demo)\n{framing.DISCLAIMER}\n{'-' * 72}"


def _ask(question: Question, choices: list[tuple[str, str]]) -> str | None:
    """Prompt using an explicit (label, token) choice list; return the chosen token, or None."""
    options = "  ".join(f"[{i}] {label}" for i, (label, _token) in enumerate(choices, 1))
    while True:
        print(f"\n {question.prompt}")
        print(f"   {options}   [q] quit")
        try:
            raw = input(" > ").strip()
        except EOFError:
            return None
        if raw == "q":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(choices):
            return choices[int(raw) - 1][1]
        print(" (invalid choice)")


def _confirm(label: str) -> bool:
    print(f"\n You indicated: {label}. Type 'y' to confirm, anything else to re-answer.")
    try:
        return input(" confirm > ").strip().lower() == "y"
    except EOFError:
        return False  # ponytail: EOF = can't confirm, treat as unconfirmed (consistent with _ask)


def _answer(
    question: Question,
    choices: list[tuple[str, str]],
    *,
    danger_value: str,
    label: str | None,
) -> str | None:
    """CLI answer with fat-finger confirmation on a red flag's danger answer."""
    choice = _ask(question, choices)
    if choice is None:
        return None
    if label is not None and choice == danger_value and not _confirm(label):
        return _answer(question, choices, danger_value=danger_value, label=label)
    return choice


def _format_top_k(ranked: list[Candidate]) -> str:
    names = schema.display_names()
    lines = [" CURRENT POSSIBILITIES (not a diagnosis)"]
    for i, cand in enumerate(ranked[:TOP_K], 1):
        lines.append(f"  {i}. {names.get(cand.object_id, cand.object_id):20} {cand.score:.0%}")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Know-Your-Health triage demo")
    parser.add_argument(
        "--full",
        action="store_true",
        help="include the emergency red-flag pre-screen before triage (skipped by default)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    store = schema.build_triage_store()
    engine = build_engine(store)

    # 1. Emergency pre-screen (with fat-finger confirmation) -- opt-in via --full.
    print(_CLEAR + _header())
    if args.full:
        for flag in RED_FLAGS:
            q = Question(id=flag.id, prompt=flag.prompt, value_space=list(flag.value_space))
            answer = _answer(q, _RED_FLAG_SCALE, danger_value=flag.danger_value, label=flag.label)
            if answer is None:
                print("\n (ended)")
                return 0
            if answer == flag.danger_value:
                print(_CLEAR + _header())
                print("\n" + framing.escalation_message(flag.label))
                return 0

    # 2. Belief-driven questioning with a live top-k.
    session = engine.start_session(SessionMode.GUESS)
    while True:
        ranked = engine.result(session).ranked
        stop, _why = engine.should_stop(session)
        print(_CLEAR + _header())
        print("\n" + _format_top_k(ranked))
        if stop:
            print("\n" + framing.format_differential(ranked, schema.display_names()))
            return 0
        attr = engine.select_question(session)
        if attr is None:
            print("\n" + framing.format_differential(ranked, schema.display_names()))
            return 0
        q = Question(
            id=attr.id,
            prompt=schema.SYMPTOM_PROMPTS.get(attr.id, attr.id),
            value_space=list(attr.value_space),
        )
        answer = _answer(q, _TRIAGE_SCALE, danger_value="", label=None)  # no red-flag confirm
        if answer is None:
            print("\n (ended)")
            return 0
        session = engine.apply_answer(session, attr.id, answer)


if __name__ == "__main__":
    sys.exit(main())
