import urllib.error

import pytest

from kyh_triage import context, schema
from kym.model.enums import SessionMode


def test_build_context_demo_uses_the_curated_schema() -> None:
    ctx = context.build_context("demo")

    assert {o.id for o in ctx.store.list_objects()} == set(schema.CONDITIONS)
    assert ctx.names == schema.display_names()
    assert ctx.prompts == schema.SYMPTOM_PROMPTS
    session = ctx.engine.start_session(SessionMode.GUESS)
    assert ctx.engine.result(session).is_normalized is True


def test_build_context_ddxplus_uses_naive_bayes_over_the_real_store() -> None:
    try:
        ctx = context.build_context("ddxplus")
    except (urllib.error.URLError, OSError) as exc:
        pytest.skip(f"DDXPlus download unavailable: {exc}")

    session = ctx.engine.start_session(SessionMode.GUESS)
    assert ctx.engine.result(session).is_normalized is True
    assert ctx.names
    assert ctx.prompts


def test_build_context_noisy_or_kernel_is_orthogonal_to_demo_data() -> None:
    # The kernel axis is independent of the data axis: --noisy-or alone runs the
    # NoisyOR kernel over the default demo store (no data flag, no download).
    ctx = context.build_context("demo", "noisy_or")

    assert {o.id for o in ctx.store.list_objects()} == set(schema.CONDITIONS)
    session = ctx.engine.start_session(SessionMode.GUESS)
    assert ctx.engine.result(session).is_normalized is False


def test_build_context_noisy_or_combines_with_ddxplus_data() -> None:
    try:
        ctx = context.build_context("ddxplus", "noisy_or")
    except (urllib.error.URLError, OSError) as exc:
        pytest.skip(f"DDXPlus download unavailable: {exc}")

    session = ctx.engine.start_session(SessionMode.GUESS)
    assert ctx.engine.result(session).is_normalized is False
