import pytest

from kyh_debug.sessions import SessionManager


def test_create_unknown_data_raises_keyerror() -> None:
    manager = SessionManager()

    with pytest.raises(KeyError):
        manager.create("not_a_real_data", "naive_bayes")


def test_create_unknown_kernel_raises_keyerror() -> None:
    manager = SessionManager()

    with pytest.raises(KeyError):
        manager.create("demo", "not_a_real_kernel")


def test_state_unknown_session_id_raises_keyerror() -> None:
    manager = SessionManager()

    with pytest.raises(KeyError):
        manager.state("does-not-exist")


def test_create_demo_session_starts_with_a_question_and_no_undo() -> None:
    manager = SessionManager()

    state = manager.create("demo", "naive_bayes")

    assert state["data"] == "demo"
    assert state["kernel"] == "naive_bayes"
    assert state["answers"] == {}
    assert state["can_undo"] is False
    assert state["stopped"] is False
    assert state["next_question"] is not None
    assert state["ranked"]
    assert state["eligible_ranking"]


def test_answer_updates_state_and_enables_undo() -> None:
    manager = SessionManager()
    state = manager.create("demo", "naive_bayes")
    session_id = state["session_id"]
    attr_id = state["next_question"]["attribute_id"]

    updated = manager.answer(session_id, attr_id, "yes")

    assert updated["answers"] == {attr_id: "yes"}
    assert updated["asked"] == [attr_id]
    assert updated["can_undo"] is True


def test_undo_reverts_the_last_answer() -> None:
    manager = SessionManager()
    state = manager.create("demo", "naive_bayes")
    session_id = state["session_id"]
    attr_id = state["next_question"]["attribute_id"]
    manager.answer(session_id, attr_id, "yes")

    reverted = manager.undo(session_id)

    assert reverted["answers"] == {}
    assert reverted["can_undo"] is False


def test_undo_with_no_prior_answer_is_a_no_op() -> None:
    manager = SessionManager()
    state = manager.create("demo", "naive_bayes")
    session_id = state["session_id"]

    reverted = manager.undo(session_id)

    assert reverted["answers"] == {}
    assert reverted["can_undo"] is False


def test_candidate_cells_reports_counts_for_answered_attributes() -> None:
    manager = SessionManager()
    state = manager.create("demo", "naive_bayes")
    session_id = state["session_id"]
    attr_id = state["next_question"]["attribute_id"]
    manager.answer(session_id, attr_id, "yes")
    object_id = state["ranked"][0]["object_id"]

    detail = manager.candidate_cells(session_id, object_id)

    assert detail["object_id"] == object_id
    assert attr_id in detail["cells"]
    assert "mean" in detail["cells"][attr_id]
