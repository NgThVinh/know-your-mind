import json
import urllib.error
from pathlib import Path

import pytest

from kyh_triage import ddxplus
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode


def test_fetch_file_downloads_when_not_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_urlretrieve(url: str, dest: Path) -> None:
        calls.append(url)
        dest.write_text("downloaded content")

    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    path = ddxplus.fetch_file("thing.json", tmp_path)

    assert path == tmp_path / "thing.json"
    assert path.read_text() == "downloaded content"
    assert calls == [
        "https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main/thing.json"
    ]


def test_fetch_file_skips_download_when_already_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cached = tmp_path / "thing.json"
    cached.write_text("already here")

    msg = "should not download when the file is already cached"

    def fail_if_called(_url: str, _dest: Path) -> None:
        raise AssertionError(msg)

    monkeypatch.setattr("urllib.request.urlretrieve", fail_if_called)

    path = ddxplus.fetch_file("thing.json", tmp_path)

    assert path.read_text() == "already here"


def test_load_evidences_keeps_binary_including_antecedents(tmp_path: Path) -> None:
    raw = {
        "E_1": {
            "is_antecedent": False,
            "data_type": "B",
            "question_en": "Do you have symptom one?",
        },
        "E_2": {
            "is_antecedent": False,
            "data_type": "B",
            "question_en": "Do you have symptom two?",
        },
        "E_3": {"is_antecedent": True, "data_type": "B", "question_en": "Antecedent question"},
        "E_4": {"is_antecedent": False, "data_type": "M", "question_en": "Multi-choice question"},
    }
    path = tmp_path / "release_evidences.json"
    path.write_text(json.dumps(raw))

    evidences = ddxplus.load_evidences(path)

    # antecedent E_3 is now kept (binary); only the multi-choice E_4 is dropped.
    assert set(evidences) == {"E_1", "E_2", "E_3"}
    assert evidences["E_1"] == ddxplus.EvidenceMeta(
        code="E_1", question_en="Do you have symptom one?"
    )


def test_load_conditions_keeps_symptoms_and_antecedents(tmp_path: Path) -> None:
    raw = {
        "Condition A": {
            "symptoms": {"E_1": {}, "E_2": {}},
            "antecedents": {"E_9": {}},
            "severity": 2,
        },
        "Condition B": {"symptoms": {"E_2": {}, "E_3": {}}, "antecedents": {}, "severity": 1},
    }
    path = tmp_path / "release_conditions.json"
    path.write_text(json.dumps(raw))

    conditions = ddxplus.load_conditions(path)

    a = conditions["Condition A"]
    assert a.symptom_codes == frozenset({"E_1", "E_2"})
    assert a.antecedent_codes == frozenset({"E_9"})
    assert a.applicable_codes == frozenset({"E_1", "E_2", "E_9"})
    assert conditions["Condition B"].antecedent_codes == frozenset()


def test_tally_counts_counts_present_and_applicable_absent_evidences(tmp_path: Path) -> None:
    conditions = {
        "Condition A": ddxplus.ConditionMeta(
            name="Condition A", symptom_codes=frozenset({"E_1", "E_2"})
        ),
        "Condition B": ddxplus.ConditionMeta(
            name="Condition B", symptom_codes=frozenset({"E_2", "E_3"})
        ),
    }
    binary_codes = {"E_1", "E_2", "E_3"}
    path = tmp_path / "validate.csv"
    path.write_text(
        "PATHOLOGY,EVIDENCES\n"
        "Condition A,\"['E_1']\"\n"
        "Condition A,\"['E_2']\"\n"
        'Condition A,"[]"\n'
        "Condition B,\"['E_2', 'E_3']\"\n"
    )

    tallies = ddxplus.tally_counts(path, conditions, binary_codes)

    assert tallies == {
        ("Condition A", "E_1"): {"yes": 1.0, "no": 2.0},
        ("Condition A", "E_2"): {"yes": 1.0, "no": 2.0},
        ("Condition B", "E_2"): {"yes": 1.0, "no": 0.0},
        ("Condition B", "E_3"): {"yes": 1.0, "no": 0.0},
    }


def test_tally_counts_skips_evidences_not_applicable_to_the_condition(tmp_path: Path) -> None:
    # E_3 is not in Condition A's own symptom_codes -- structurally inapplicable,
    # never tallied for Condition A even though it's a valid binary code.
    conditions = {
        "Condition A": ddxplus.ConditionMeta(name="Condition A", symptom_codes=frozenset({"E_1"})),
    }
    binary_codes = {"E_1", "E_3"}
    path = tmp_path / "validate.csv"
    path.write_text("PATHOLOGY,EVIDENCES\nCondition A,\"['E_1', 'E_3']\"\n")

    tallies = ddxplus.tally_counts(path, conditions, binary_codes)

    assert tallies == {("Condition A", "E_1"): {"yes": 1.0, "no": 0.0}}


def test_tally_counts_tallies_antecedent_codes(tmp_path: Path) -> None:
    conditions = {
        "Condition A": ddxplus.ConditionMeta(
            name="Condition A",
            symptom_codes=frozenset({"E_1"}),
            antecedent_codes=frozenset({"E_9"}),
        ),
    }
    binary_codes = {"E_1", "E_9"}
    path = tmp_path / "validate.csv"
    path.write_text(
        "PATHOLOGY,EVIDENCES\nCondition A,\"['E_1', 'E_9']\"\nCondition A,\"['E_1']\"\n"
    )

    tallies = ddxplus.tally_counts(path, conditions, binary_codes)

    # E_9 is an antecedent but still tallied: present once, absent once.
    assert tallies[("Condition A", "E_9")] == {"yes": 1.0, "no": 1.0}


def test_build_store_seeds_cells_from_tallied_counts(tmp_path: Path) -> None:
    (tmp_path / "release_evidences.json").write_text(
        json.dumps(
            {
                "E_1": {"is_antecedent": False, "data_type": "B", "question_en": "q1"},
                "E_2": {"is_antecedent": False, "data_type": "B", "question_en": "q2"},
                "E_3": {"is_antecedent": False, "data_type": "B", "question_en": "q3"},
            }
        )
    )
    (tmp_path / "release_conditions.json").write_text(
        json.dumps(
            {
                "Condition A": {"symptoms": {"E_1": {}, "E_2": {}}, "antecedents": {}},
                "Condition B": {"symptoms": {"E_2": {}, "E_3": {}}, "antecedents": {}},
            }
        )
    )
    (tmp_path / "validate.csv").write_text(
        "PATHOLOGY,EVIDENCES\n"
        "Condition A,\"['E_1']\"\n"
        "Condition A,\"['E_2']\"\n"
        'Condition A,"[]"\n'
        "Condition B,\"['E_2', 'E_3']\"\n"
    )

    store = ddxplus.build_store(cache_dir=tmp_path)

    assert {o.id for o in store.list_objects()} == {"Condition A", "Condition B"}
    assert {a.id for a in store.list_attributes()} == {"E_1", "E_2", "E_3"}
    # Condition A: E_1 yes=1/no=2 -- "no" should be more likely than "yes".
    cell_a_e1 = store.get_cell("Condition A", "E_1")
    assert cell_a_e1.mean("no") > cell_a_e1.mean("yes")
    # Condition B: E_2 yes=1/no=0 -- "yes" should be more likely than "no".
    cell_b_e2 = store.get_cell("Condition B", "E_2")
    assert cell_b_e2.mean("yes") > cell_b_e2.mean("no")
    # provenance is tagged, per CLAUDE.md invariant 6.
    assert cell_a_e1.provenance[0].source == "SEED:ddxplus"


def test_build_store_drives_every_condition_into_its_own_top_3() -> None:
    try:
        store = ddxplus.build_store()
    except (urllib.error.URLError, OSError) as exc:
        pytest.skip(f"DDXPlus download unavailable: {exc}")

    kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
    engine = InferenceEngine(
        store=store,
        kernel=kernel,
        gating=PreconditionGating(),
        config=EngineConfig(max_questions=None),
    )

    for obj in store.list_objects():
        truth = {
            attr.id
            for attr in store.list_attributes()
            if store.get_cell(obj.id, attr.id).mean("yes")
            > store.get_cell(obj.id, attr.id).mean("no")
        }
        session = engine.start_session(SessionMode.GUESS)
        while True:
            stop, _why = engine.should_stop(session)
            if stop:
                break
            attr = engine.select_question(session)
            if attr is None:
                break
            answer = "yes" if attr.id in truth else "no"
            session = engine.apply_answer(session, attr.id, answer)
        ranked = engine.result(session).ranked
        top3 = [candidate.object_id for candidate in ranked[:3]]
        assert obj.id in top3, f"{obj.id} not in top-3 of its own differential: {top3}"
