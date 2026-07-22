import json
from pathlib import Path

import pytest

from kyh_triage import ddxplus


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


def test_load_evidences_keeps_only_binary_non_antecedent(tmp_path: Path) -> None:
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
        "E_3": {
            "is_antecedent": True,
            "data_type": "B",
            "question_en": "Antecedent question",
        },
        "E_4": {
            "is_antecedent": False,
            "data_type": "M",
            "question_en": "Multi-choice question",
        },
    }
    path = tmp_path / "release_evidences.json"
    path.write_text(json.dumps(raw))

    evidences = ddxplus.load_evidences(path)

    assert set(evidences) == {"E_1", "E_2"}
    assert evidences["E_1"] == ddxplus.EvidenceMeta(
        code="E_1", question_en="Do you have symptom one?"
    )


def test_load_conditions_keeps_each_conditions_own_symptom_codes(tmp_path: Path) -> None:
    raw = {
        "Condition A": {
            "symptoms": {"E_1": {}, "E_2": {}},
            "antecedents": {"E_9": {}},
            "severity": 2,
        },
        "Condition B": {
            "symptoms": {"E_2": {}, "E_3": {}},
            "antecedents": {},
            "severity": 1,
        },
    }
    path = tmp_path / "release_conditions.json"
    path.write_text(json.dumps(raw))

    conditions = ddxplus.load_conditions(path)

    assert conditions["Condition A"] == ddxplus.ConditionMeta(
        name="Condition A", symptom_codes=frozenset({"E_1", "E_2"})
    )
    assert conditions["Condition B"].symptom_codes == frozenset({"E_2", "E_3"})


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
