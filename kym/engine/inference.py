from collections.abc import Iterable

from kym.config import EngineConfig
from kym.engine.gating import GatingPolicy
from kym.engine.session import Session
from kym.kernel.base import InferenceKernel, KernelResult
from kym.model.attribute import Attribute
from kym.model.enums import SessionMode
from kym.storage.base import KnowledgeStore


class InferenceEngine:
    """Kernel-agnostic orchestrator: drives the ask-answer-update-stop loop.

    Holds ONE injected kernel; swapping kernels = constructing with a
    different one. The engine contains zero inference math. It NEVER reads
    inside a BeliefState (invariant 1) -- it passes `session.belief` to
    kernel methods and stores the return value. See architecture.md section 5.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        kernel: InferenceKernel,
        gating: GatingPolicy,
        config: EngineConfig,
    ) -> None:
        self._store = store
        self._kernel = kernel
        self._gating = gating
        self._config = config

    def start_session(
        self,
        mode: SessionMode,
        candidate_filter: set[str] | None = None,
    ) -> Session:
        all_ids = {o.id for o in self._store.list_objects()}
        if candidate_filter is None:
            candidates = all_ids
        else:
            unknown = candidate_filter - all_ids
            if unknown:
                msg = f"candidate_filter references unknown object ids: {sorted(unknown)}"
                raise ValueError(msg)
            candidates = candidate_filter
        priors = self._priors_for(candidates)
        belief = self._kernel.init_belief(candidates, priors)
        return Session(mode=mode, belief=belief, live=set(candidates))

    def eligible_attributes(self, session: Session) -> list[Attribute]:
        return [
            attr
            for attr in self._store.list_attributes()
            if attr.id not in session.asked
            and self._gating.is_eligible(attr, session.answers)
        ]

    def select_question(self, session: Session) -> Attribute | None:
        eligible = self.eligible_attributes(session)
        if not eligible:
            return None
        # Stable argmax: first in iteration order on ties (Python's max keeps
        # the first max element for equal keys). information_gain is called
        # per attribute; the kernel owns the math.
        return max(
            eligible,
            key=lambda attr: self._kernel.information_gain(attr.id, session.belief),
        )

    def apply_answer(self, session: Session, attribute_id: str, answer: str) -> Session:
        new_answers = {**session.answers, attribute_id: answer}
        new_asked = session.asked | {attribute_id}
        new_belief = self._kernel.update(session.belief, attribute_id, answer)
        pruned = self._kernel.advise_pruning(new_belief)
        new_live = pruned if pruned is not None else session.live
        return Session(
            mode=session.mode,
            belief=new_belief,
            answers=new_answers,
            asked=new_asked,
            live=new_live,
        )

    def should_stop(self, session: Session) -> tuple[bool, str]:
        ok, why = self._kernel.is_conclusive(session.belief)
        if ok:
            return True, why
        if not self.eligible_attributes(session):
            return True, "exhausted"
        max_q = self._config.max_questions
        if max_q is not None and len(session.asked) >= max_q:
            return True, "max_questions"
        return False, ""

    def result(self, session: Session) -> KernelResult:
        return self._kernel.result(session.belief)

    def _priors_for(self, candidates: Iterable[str]) -> dict[str, float]:
        stored_priors = self._store.get_priors()
        priors: dict[str, float] = {}
        for object_id in candidates:
            prior = stored_priors.get(object_id)
            if prior is not None:
                priors[object_id] = prior.weight
            else:
                priors[object_id] = self._store.get_object(object_id).prior_weight
        return priors
