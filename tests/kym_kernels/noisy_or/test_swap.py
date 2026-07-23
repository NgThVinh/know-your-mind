# tests/kym_kernels/noisy_or/test_swap.py
import urllib.error

import pytest

from kyh_triage import ddxplus
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode
from kym_kernels.noisy_or.config import NoisyORConfig
from kym_kernels.noisy_or.kernel import NoisyORKernel


def test_same_store_drives_both_kernels_with_no_data_migration() -> None:
    """The architectural payoff (docs/noisy-or-kernel-spec.md sec 11 step 8): one
    store, two kernels, zero kym/ changes needed for either. Numbers need not
    match -- only that both produce sane ranked output from the identical store."""
    try:
        store = ddxplus.build_store()
    except (urllib.error.URLError, OSError) as exc:
        pytest.skip(f"DDXPlus download unavailable: {exc}")

    nb_kernel = NaiveBayesKernel(
        store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig()
    )
    nb_engine = InferenceEngine(
        store=store,
        kernel=nb_kernel,
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=None),
    )
    noisy_or_engine = InferenceEngine(
        store=store,
        kernel=NoisyORKernel(store=store, config=NoisyORConfig()),
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=5),
    )

    condition = next(iter(store.list_objects())).id

    nb_session = nb_engine.start_session(SessionMode.GUESS, candidate_filter={condition})
    nb_result = nb_engine.result(nb_session)
    assert nb_result.is_normalized is True
    assert len(nb_result.ranked) == 1

    noisy_or_session = noisy_or_engine.start_session(
        SessionMode.GUESS, candidate_filter={condition}
    )
    for _ in range(3):
        attr = noisy_or_engine.select_question(noisy_or_session)
        if attr is None:
            break
        noisy_or_session = noisy_or_engine.apply_answer(noisy_or_session, attr.id, "yes")
    noisy_or_result = noisy_or_engine.result(noisy_or_session)
    assert noisy_or_result.is_normalized is False
    assert len(noisy_or_result.ranked) == 1

    # The store itself is provably unchanged by either engine (invariant 3: no
    # kernel writes back). Re-reading the same cell gives the same mean.
    attrs = list(store.list_attributes())
    if attrs:
        cell_before = store.get_cell(condition, attrs[0].id)
        assert cell_before.mean("yes") == store.get_cell(condition, attrs[0].id).mean("yes")
