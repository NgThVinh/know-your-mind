"""Interactive triage demo. Pinned non-diagnostic disclaimer, emergency
pre-screen with fat-finger confirmation, then belief-driven questioning with a
live top-k view. Pure stdlib. Run: uv run python -m kyh_triage.cli
Pass --full to include the red-flag pre-screen; by default it's skipped so the
demo goes straight to triage. Pass --ddxplus to run against the real ingested
DDXPlus store instead of the curated demo schema (first run downloads and
caches the dataset; see docs/superpowers/specs/2026-07-22-kyh-ddxplus-ingestion-design.md)."""

import argparse
import sys

from kyh_triage import ddxplus, framing, schema
from kyh_triage.redflags import RED_FLAGS
from kyh_triage.session_types import Question
from kyh_triage.triage import build_engine
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.engine.session import Session
from kym.kernel.base import Candidate
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode
from kym.storage.memory import InMemoryStore
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.kernel import NoisyORKernel

_CLEAR = "\033[2J\033[H"
_RED_FLAG_IDS = {f.id for f in RED_FLAGS}
TOP_K = 3
# App-layer early-stop for --ddxplus: NaiveBayesKernel's confidence_threshold=0.9
# (kym.config default, tuned for the curated 7-condition demo) is unreachable on
# the real 49-condition DDXPlus store -- verified empirically, a full/optimal
# symptom profile for the correct answer still only reaches ~23% once normalized
# across 49 candidates with real overlapping symptom clusters. Stop once the top
# candidate clearly leads the runner-up instead of waiting for an unreachable
# absolute bar. Lives here, not in kym/, so the frozen core needs no change.
_MARGIN_MIN_QUESTIONS = 8
_MARGIN_RATIO = 2.0
_MARGIN_MIN_CANDIDATES = 2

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


def _format_top_k(ranked: list[Candidate], names: dict[str, str]) -> str:
    lines = [" CURRENT POSSIBILITIES (not a diagnosis)"]
    for i, cand in enumerate(ranked[:TOP_K], 1):
        lines.append(f"  {i}. {names.get(cand.object_id, cand.object_id):20} {cand.score:.0%}")
    return "\n".join(lines)


def _leading_margin_reached(ranked: list[Candidate], asked_count: int) -> bool:
    """See _MARGIN_MIN_QUESTIONS/_MARGIN_RATIO. Verified against the real store:
    genuinely separable conditions cross a 2x lead within 15-20 questions;
    genuinely ambiguous ones (real symptom overlap) correctly never falsely
    cross it and keep asking."""
    if asked_count < _MARGIN_MIN_QUESTIONS or len(ranked) < _MARGIN_MIN_CANDIDATES:
        return False
    if ranked[1].score <= 0:
        return True
    return ranked[0].score / ranked[1].score >= _MARGIN_RATIO


def _run_prescreen() -> int | None:
    """Red-flag pre-screen; returns 0 (escalated/ended) or None (clear, continue)."""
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
    return None


def _apply_sex(engine: InferenceEngine, session: Session) -> Session | None:
    """Ask SEX once upfront for the DDXPlus path; return updated session or None on quit."""
    sex_q = Question(
        id=ddxplus.SEX_ATTR,
        prompt="What is your biological sex?",
        value_space=list(ddxplus.SEX_VALUES),
    )
    sex_ans = _ask(sex_q, [("male", "M"), ("female", "F")])
    if sex_ans is None:
        return None
    return engine.apply_answer(session, ddxplus.SEX_ATTR, sex_ans)


def _run_ddxplus_prelude(
    engine: InferenceEngine,
    session: Session,
    store: InMemoryStore,
    prompts: dict[str, str],
) -> Session | None:
    """SEX question, then the common-symptom checklist -- both upfront, before
    the belief-driven loop, for the --ddxplus/--noisy-or paths only."""
    after_sex = _apply_sex(engine, session)
    if after_sex is None:
        return None
    return _run_common_symptom_checklist(engine, after_sex, store, prompts)


def _run_common_symptom_checklist(
    engine: InferenceEngine,
    session: Session,
    store: InMemoryStore,
    prompts: dict[str, str],
) -> Session | None:
    """Let the patient volunteer common symptoms upfront instead of only ever
    being asked one at a time -- the missing "user offers, engine incorporates"
    direction alongside the existing "engine asks, user answers" loop (the
    explicit/implicit symptom split, docs/kyh-data-sources.md)."""
    common = ddxplus.common_symptoms(store)
    print(
        "\n Do you have any of these common symptoms? (comma-separated numbers, or blank for none)"
    )
    for i, attr_id in enumerate(common, 1):
        print(f"   [{i}] {prompts.get(attr_id, attr_id)}")
    try:
        raw = input(" > ").strip()
    except EOFError:
        return None
    if raw == "q":
        return None
    chosen = {
        common[int(token) - 1]
        for token in raw.split(",")
        if token.strip().isdigit() and 1 <= int(token) <= len(common)
    }
    for attr_id in chosen:
        session = engine.apply_answer(session, attr_id, "yes")
    return session


def _ddxplus_engine(store: InMemoryStore) -> InferenceEngine:
    """Uncapped engine for the DDXPlus store -- the curated demo's MAX_QUESTIONS=15
    tuning was measured to under-converge on this store's larger attribute space
    (docs/superpowers/specs/2026-07-22-kyh-ddxplus-ingestion-design.md)."""
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    return InferenceEngine(
        store=store,
        kernel=kernel,
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=None),
    )


def _noisy_or_engine(store: InMemoryStore) -> InferenceEngine:
    """Same DDXPlus store as --ddxplus, driven by the multi-disease noisy-OR
    kernel instead of NaiveBayesKernel -- proves the seam accepts a second,
    heavier kernel with zero data migration (docs/noisy-or-kernel-spec.md)."""
    kernel = NoisyORKernel(store=store, config=NoisyORConfig())
    return InferenceEngine(
        store=store,
        kernel=kernel,
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=None),
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Know-Your-Health triage demo")
    parser.add_argument(
        "--full",
        action="store_true",
        help="include the emergency red-flag pre-screen before triage (skipped by default)",
    )
    store_group = parser.add_mutually_exclusive_group()
    store_group.add_argument(
        "--ddxplus",
        action="store_true",
        help="use the real ingested DDXPlus store instead of the curated demo schema",
    )
    store_group.add_argument(
        "--noisy-or",
        action="store_true",
        help="use the multi-disease noisy-OR kernel over the real DDXPlus store"
        " instead of NaiveBayesKernel",
    )
    return parser.parse_args(argv)


def _run_triage_loop(
    engine: InferenceEngine,
    session: Session,
    names: dict[str, str],
    prompts: dict[str, str],
    *,
    use_margin_stop: bool,
) -> int:
    """Belief-driven questioning with a live top-k, until the kernel (or, for
    --ddxplus only, the app-layer margin check -- see _leading_margin_reached)
    says the differential is settled, or questions run out."""
    while True:
        ranked = engine.result(session).ranked
        stop, _why = engine.should_stop(session)
        if not stop and use_margin_stop:
            stop = _leading_margin_reached(ranked, len(session.asked))
        print(_CLEAR + _header())
        print("\n" + _format_top_k(ranked, names))
        if stop:
            print("\n" + framing.format_differential(ranked, names))
            return 0
        attr = engine.select_question(session)
        if attr is None:
            print("\n" + framing.format_differential(ranked, names))
            return 0
        q = Question(
            id=attr.id,
            prompt=prompts.get(attr.id, attr.id),
            value_space=list(attr.value_space),
        )
        answer = _answer(q, _TRIAGE_SCALE, danger_value="", label=None)  # no red-flag confirm
        if answer is None:
            print("\n (ended)")
            return 0
        session = engine.apply_answer(session, attr.id, answer)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.ddxplus or args.noisy_or:
        print(_CLEAR + _header())
        print("\n Building store from real DDXPlus data (cached after first run)...")
        store = ddxplus.build_store()
        engine = _noisy_or_engine(store) if args.noisy_or else _ddxplus_engine(store)
        names = {o.id: o.id for o in store.list_objects()}
        evidences = ddxplus.load_evidences(
            ddxplus.fetch_file("release_evidences.json", ddxplus.default_cache_dir())
        )
        prompts = {code: meta.question_en for code, meta in evidences.items()}
    else:
        store = schema.build_triage_store()
        engine = build_engine(store)
        names = schema.display_names()
        prompts = schema.SYMPTOM_PROMPTS

    # 1. Emergency pre-screen (with fat-finger confirmation) -- opt-in via --full.
    print(_CLEAR + _header())
    if args.full:
        rc = _run_prescreen()
        if rc is not None:
            return rc

    # 2. Belief-driven questioning with a live top-k.
    session = engine.start_session(SessionMode.GUESS)
    if args.ddxplus or args.noisy_or:
        session = _run_ddxplus_prelude(engine, session, store, prompts)
        if session is None:
            print("\n (ended)")
            return 0
    return _run_triage_loop(engine, session, names, prompts, use_margin_stop=args.ddxplus)


if __name__ == "__main__":
    sys.exit(main())
