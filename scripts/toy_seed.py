"""Non-interactive smoke run: prove the full stack converges on the toy dataset.

Runs a GUESS session for every animal, answering truthfully via the oracle,
and verifies the engine's top guess matches. Prints a transcript and exits
non-zero if any animal fails to converge.

Run: uv run python scripts/toy_seed.py
"""

import sys

from _toy import ANIMALS, build_toy_store, oracle

from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode
from kym.storage.memory import InMemoryStore


def _engine(store: InMemoryStore) -> InferenceEngine:
    # 0.8, not the core default 0.9: SoftLikelihood's fixed match/mismatch
    # ratio means a single answer never moves the odds more than ~5x, so a
    # 0.9 bar demands several corroborating questions even once a guess is
    # obvious. Demo-only tuning; kym/config.py's default is untouched.
    config = NaiveBayesConfig(confidence_threshold=0.8)
    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=config)
    return InferenceEngine(
        store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
    )


def run_one(
    engine: InferenceEngine, store: InMemoryStore, target: str
) -> tuple[str | None, int, list[str]]:
    session = engine.start_session(SessionMode.GUESS)
    steps = 0
    transcript = []
    while True:
        ok, why = engine.should_stop(session)
        if ok:
            transcript.append(f"  stop: {why}")
            break
        q = engine.select_question(session)
        if q is None:
            transcript.append("  stop: no questions")
            break
        answer = oracle(store, target, q.id)
        session = engine.apply_answer(session, q.id, answer)
        steps += 1
        top = engine.result(session).ranked[0]
        transcript.append(f"  Q{steps}: {q.id}={answer}  -> top={top.object_id} ({top.score:.2f})")
    ranked = engine.result(session).ranked
    guess = ranked[0].object_id if ranked else None
    return guess, steps, transcript


def main() -> int:
    store = build_toy_store()
    engine = _engine(store)
    failures = []
    for animal in ANIMALS:
        guess, steps, transcript = run_one(engine, store, animal)
        ok = guess == animal
        print(f"[{'OK' if ok else 'FAIL'}] target={animal}  steps={steps}  guess={guess}")
        for line in transcript:
            print(line)
        if not ok:
            failures.append(animal)
    converged = len(ANIMALS) - len(failures)
    print(f"\n{converged}/{len(ANIMALS)} objects converged")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
