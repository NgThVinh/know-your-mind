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
from kym.storage.memory import InMemoryStore
from kym.storage.sqlite import SqliteStore
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.kernel import NoisyORKernel

DataSource = Literal["demo", "ddxplus"]
KernelChoice = Literal["naive_bayes", "noisy_or"]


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


def build_context(data: DataSource, kernel: KernelChoice = "naive_bayes") -> SessionContext:
    """Build the store/kernel/engine/display-strings bundle for a (data, kernel) pair.

    `data` picks the store and display strings only:
      "demo":    the curated 7-condition schema (kyh_triage.schema).
      "ddxplus": the real ingested DDXPlus store.
      "vinmec":  the LLM-ingested Vietnamese Vinmec store.
    `kernel` picks the inference kernel only, independently of `data`:
      "naive_bayes": the default single-candidate NaiveBayesKernel.
      "noisy_or":    the multi-disease NoisyORKernel (docs/noisy-or-kernel-spec.md).

    Both axes are independent of the CLI's `--full` flag, which toggles the
    red-flag pre-screen and is orthogonal to store/kernel selection.
    """
    store, names, prompts, max_questions = _build_data(data)
    inference_kernel = _build_kernel(store, kernel, data)
    engine = InferenceEngine(
        store=store,
        kernel=inference_kernel,
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=max_questions),
    )
    return SessionContext(
        store=store, kernel=inference_kernel, engine=engine, names=names, prompts=prompts
    )


def _build_data(
    data: DataSource,
) -> tuple[KnowledgeStore, dict[str, str], dict[str, str], int | None]:
    """Return (store, names, prompts, max_questions) for a data source -- no kernel."""
    if data == "demo":
        store: KnowledgeStore = schema.build_triage_store()
        return store, schema.display_names(), dict(schema.SYMPTOM_PROMPTS), triage.MAX_QUESTIONS

    store = ddxplus.build_store()
    evidences = ddxplus.load_evidences(
        ddxplus.fetch_file("release_evidences.json", ddxplus.default_cache_dir())
    )
    names = {o.id: o.id for o in store.list_objects()}
    prompts = {code: meta.question_en for code, meta in evidences.items()}
    return store, names, prompts, None


def _build_kernel(store: KnowledgeStore, kernel: KernelChoice, data: DataSource) -> InferenceKernel:
    if kernel == "noisy_or":
        return NoisyORKernel(store=store, config=NoisyORConfig())
    if data == "demo":
        # The demo tunes NaiveBayes's confidence threshold for its 7 conditions.
        assert isinstance(store, InMemoryStore)  # noqa: S101 -- demo always builds one
        return triage.build_kernel(store)
    return NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
