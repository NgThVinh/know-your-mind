"""Builds the (store, kernel, engine, display names, prompts) bundle that
kyh_triage's CLI and kyh_debug's live sessions both need -- one place
owning "which store/kernel for which mode" instead of duplicating it in
every consumer. See docs/superpowers/specs/2026-07-23-kyh-debug-web-design.md."""

from dataclasses import dataclass
from typing import Literal

from kyh_triage import ddxplus, schema, triage
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.base import InferenceKernel
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.storage.base import KnowledgeStore
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.kernel import NoisyORKernel

Mode = Literal["demo", "ddxplus", "noisy_or"]


@dataclass(frozen=True)
class SessionContext:
    """Everything a caller needs to start and inspect a session.

    `kernel` is exposed alongside `engine` because InferenceEngine keeps its
    kernel private by design, and kyh_debug's Debugger needs store+kernel+
    engine as three separate arguments.
    """

    store: KnowledgeStore
    kernel: InferenceKernel
    engine: InferenceEngine
    names: dict[str, str]
    prompts: dict[str, str]


def build_context(mode: Mode) -> SessionContext:
    """Build the store/kernel/engine/display-strings bundle for `mode`.

    "demo": the curated 7-condition schema + NaiveBayesKernel (kyh_triage.schema).
    "ddxplus": the real ingested DDXPlus store + NaiveBayesKernel.
    "noisy_or": the same DDXPlus store, driven by the multi-disease NoisyORKernel
    instead (docs/noisy-or-kernel-spec.md).

    `mode` names the store/kernel choice only -- independent of the CLI's
    `--full` flag, which toggles the red-flag pre-screen and is orthogonal.
    """
    if mode == "demo":
        store = schema.build_triage_store()
        kernel: InferenceKernel = triage.build_kernel(store)
        engine = InferenceEngine(
            store=store,
            kernel=kernel,
            gating=PreconditionGating(),
            config=EngineConfig(max_questions=triage.MAX_QUESTIONS),
        )
        return SessionContext(
            store=store,
            kernel=kernel,
            engine=engine,
            names=schema.display_names(),
            prompts=dict(schema.SYMPTOM_PROMPTS),
        )

    store = ddxplus.build_store()
    kernel = _ddxplus_kernel(store, mode)
    engine = InferenceEngine(
        store=store,
        kernel=kernel,
        gating=PreconditionGating(),
        # Uncapped: the curated demo's MAX_QUESTIONS=15 tuning under-converges
        # on DDXPlus's larger attribute space (verified empirically).
        config=EngineConfig(max_questions=None),
    )
    evidences = ddxplus.load_evidences(
        ddxplus.fetch_file("release_evidences.json", ddxplus.default_cache_dir())
    )
    return SessionContext(
        store=store,
        kernel=kernel,
        engine=engine,
        names={o.id: o.id for o in store.list_objects()},
        prompts={code: meta.question_en for code, meta in evidences.items()},
    )


def _ddxplus_kernel(store: KnowledgeStore, mode: Mode) -> InferenceKernel:
    if mode == "noisy_or":
        return NoisyORKernel(store=store, config=NoisyORConfig())
    return NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
