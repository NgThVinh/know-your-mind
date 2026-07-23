from kyh_triage import schema, triage
from kyh_triage.redflags import RED_FLAGS, RedFlagScreen
from kyh_triage.session_types import AnswerFn, Question
from kyh_triage.triage import MAX_QUESTIONS, TriageSession, build_engine
from kym.kernel.naive_bayes import NaiveBayesKernel

_RED_FLAG_IDS = {f.id for f in RED_FLAGS}


def _make_session() -> TriageSession:
    store = schema.build_triage_store()
    return TriageSession(store, build_engine(store), RedFlagScreen(), schema.display_names())


def _patient(condition: str, asked: list[str] | None = None) -> AnswerFn:
    """Answer 'no' to all red flags; answer symptoms from the truth table (Y->yes else no)."""
    truth = schema.TRUTH[condition]

    def answer(q: Question) -> str:
        if asked is not None:
            asked.append(q.id)
        if q.id in _RED_FLAG_IDS:
            return "no"
        return "yes" if truth.get(q.id) == "Y" else "no"

    return answer


def test_red_flag_escalates_before_any_triage_question() -> None:
    def answer(q: Question) -> str:
        return "yes" if q.id == RED_FLAGS[0].id else "no"

    result = _make_session().run(answer)
    assert result.escalation is not None
    assert result.differential is None
    assert result.questions_asked == 0


def test_cold_like_patient_converges_to_common_cold_by_confidence() -> None:
    result = _make_session().run(_patient("common_cold"))
    assert result.escalation is None
    assert result.differential is not None
    assert result.differential.ranked[0].object_id == "common_cold"
    assert result.questions_asked < MAX_QUESTIONS  # stopped on confidence, not the cap


def test_gated_question_only_asked_after_cough_is_yes() -> None:
    asked: list[str] = []
    _make_session().run(_patient("influenza", asked))  # influenza: cough == Y
    if schema.GATED_ATTR in asked:
        assert asked.index("cough") < asked.index(schema.GATED_ATTR)


def test_gated_question_never_asked_when_cough_is_no() -> None:
    asked: list[str] = []
    _make_session().run(_patient("migraine", asked))  # migraine: cough == N
    assert schema.GATED_ATTR not in asked


def test_build_kernel_returns_a_naive_bayes_kernel_over_the_given_store() -> None:
    store = schema.build_triage_store()

    kernel = triage.build_kernel(store)

    assert isinstance(kernel, NaiveBayesKernel)
