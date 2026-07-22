"""Interactive demo: a human plays a guessing session against the toy dataset.

Live top-k view (horizontal bars) + the current question + numbered choices.
Pure stdlib: ANSI clear/home to redraw, Unicode block chars for bars, input()
to read. No new dependency.

Run: uv run python scripts/play.py
"""

import sys

from _toy import build_toy_store

from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.base import Candidate
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.enums import SessionMode

TOP_K = 5
BAR_WIDTH = 32
_CLEAR = "\033[2J\033[H"


def format_top_k(ranked: list[Candidate], k: int = TOP_K, width: int = BAR_WIDTH) -> str:
    """Pure: render the top-k table as a string (no I/O). Leader fills the bar
    column; others scale relative to the leader. Numeric score shows true belief.
    """
    lines = [" TOP CANDIDATES", " #  obj      score  belief"]
    top = ranked[:k]
    top_score = top[0].score if top else 0.0
    for i, c in enumerate(top, 1):
        bar_len = round((c.score / top_score) * width) if top_score > 0 else 0
        bar = "█" * bar_len
        lines.append(f" {i:<2} {c.object_id:<8} {c.score:.2f}   {bar}")
    return "\n".join(lines)


def _humanize(attribute_id: str) -> str:
    return attribute_id.replace("_", " ")


def _prompt(attribute: Attribute) -> str | None:
    vs = attribute.value_space
    options = "  ".join(f"[{i}] {v}" for i, v in enumerate(vs, 1))
    while True:
        print(f"\n Q: {_humanize(attribute.id)}?")
        print(f"   {options}   [q] quit")
        try:
            raw = input(" > ").strip()
        except EOFError:
            return None
        if raw == "q":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(vs):
            return vs[int(raw) - 1]
        print(" (invalid choice)")


def main() -> int:
    store = build_toy_store()
    # 0.8, not the core default 0.9: SoftLikelihood's fixed match/mismatch
    # ratio means a single answer never moves the odds more than ~5x, so a
    # 0.9 bar demands several corroborating questions even once a guess is
    # obvious. Demo-only tuning; kym/config.py's default is untouched.
    config = NaiveBayesConfig(confidence_threshold=0.8)
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=config)
    engine = InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )
    session = engine.start_session(SessionMode.GUESS)
    qnum = 0
    while True:
        ranked = engine.result(session).ranked
        ok, why = engine.should_stop(session)
        print(_CLEAR, end="")
        print(format_top_k(ranked))
        if ok:
            top = ranked[0] if ranked else None
            guess = f"{top.object_id} ({top.score:.2f})" if top else "none"
            print(f"\n Result: {why} -- top guess: {guess}")
            return 0
        q = engine.select_question(session)
        if q is None:
            print("\n No more questions.")
            return 0
        print(f"\n question #{qnum + 1}")
        choice = _prompt(q)
        if choice is None:
            print("\n (abandoned)")
            return 0
        session = engine.apply_answer(session, q.id, choice)
        qnum += 1


if __name__ == "__main__":
    sys.exit(main())
