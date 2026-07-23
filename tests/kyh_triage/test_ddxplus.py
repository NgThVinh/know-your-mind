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
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore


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
        code="E_1", question_en="Do you have symptom one?", is_antecedent=False
    )
    assert evidences["E_3"].is_antecedent is True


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
        "PATHOLOGY,SEX,EVIDENCES\n"
        "Condition A,M,\"['E_1']\"\n"
        "Condition A,F,\"['E_2']\"\n"
        'Condition A,M,"[]"\n'
        "Condition B,F,\"['E_2', 'E_3']\"\n"
    )

    cells = ddxplus.tally_counts(path, conditions, binary_codes).cells

    assert cells[("Condition A", "E_1")] == {"yes": 1.0, "no": 2.0}
    assert cells[("Condition A", "E_2")] == {"yes": 1.0, "no": 2.0}
    assert cells[("Condition B", "E_2")] == {"yes": 1.0, "no": 0.0}
    assert cells[("Condition B", "E_3")] == {"yes": 1.0, "no": 0.0}
    # SEX is tallied per condition from the SEX column.
    assert cells[("Condition A", "SEX")] == {"M": 2.0, "F": 1.0}
    assert cells[("Condition B", "SEX")] == {"M": 0.0, "F": 1.0}


def test_tally_counts_skips_evidences_not_applicable_to_the_condition(tmp_path: Path) -> None:
    # E_3 is not in Condition A's own codes -- structurally inapplicable, never tallied.
    conditions = {
        "Condition A": ddxplus.ConditionMeta(name="Condition A", symptom_codes=frozenset({"E_1"})),
    }
    binary_codes = {"E_1", "E_3"}
    path = tmp_path / "validate.csv"
    path.write_text("PATHOLOGY,SEX,EVIDENCES\nCondition A,M,\"['E_1', 'E_3']\"\n")

    cells = ddxplus.tally_counts(path, conditions, binary_codes).cells

    assert cells[("Condition A", "E_1")] == {"yes": 1.0, "no": 0.0}
    assert ("Condition A", "E_3") not in cells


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
        "PATHOLOGY,SEX,EVIDENCES\nCondition A,M,\"['E_1', 'E_9']\"\nCondition A,F,\"['E_1']\"\n"
    )

    cells = ddxplus.tally_counts(path, conditions, binary_codes).cells

    assert cells[("Condition A", "E_9")] == {"yes": 1.0, "no": 1.0}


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
        "PATHOLOGY,SEX,EVIDENCES\n"
        "Condition A,M,\"['E_1']\"\n"
        "Condition A,F,\"['E_2']\"\n"
        'Condition A,M,"[]"\n'
        "Condition B,F,\"['E_2', 'E_3']\"\n"
    )

    store = ddxplus.build_store(cache_dir=tmp_path)

    assert {o.id for o in store.list_objects()} == {"Condition A", "Condition B"}
    assert {a.id for a in store.list_attributes()} == {"E_1", "E_2", "E_3", "SEX"}
    # Condition A: E_1 yes=1/no=2 -- "no" should be more likely than "yes".
    cell_a_e1 = store.get_cell("Condition A", "E_1")
    assert cell_a_e1.mean("no") > cell_a_e1.mean("yes")
    # Condition B: E_2 yes=1/no=0 -- "yes" should be more likely than "no".
    cell_b_e2 = store.get_cell("Condition B", "E_2")
    assert cell_b_e2.mean("yes") > cell_b_e2.mean("no")
    # provenance is tagged, per CLAUDE.md invariant 6.
    assert cell_a_e1.provenance[0].source == "SEED:ddxplus"


def test_derive_sex_gates_gates_single_sex_evidence() -> None:
    sex_yes = {
        "E_preg": {"M": 0.0, "F": 900.0},  # female-only -> gate to F
        "E_common": {"M": 500.0, "F": 480.0},  # both sexes -> not gated
        "E_prostate": {"M": 700.0, "F": 2.0},  # male-only -> gate to M
    }

    gates = ddxplus._derive_sex_gates(sex_yes)  # noqa: SLF001

    assert gates == {"E_preg": "F", "E_prostate": "M"}


def test_build_precondition_combines_sex_and_gate_symptom() -> None:
    assert ddxplus._build_precondition(None, None) is None  # noqa: SLF001

    sex_only = ddxplus._build_precondition("F", None)  # noqa: SLF001
    assert sex_only is not None
    assert sex_only.evaluate({"SEX": "F"}) is True
    assert sex_only.evaluate({"SEX": "M"}) is False

    gate_only = ddxplus._build_precondition(None, "cough")  # noqa: SLF001
    assert gate_only is not None
    assert gate_only.evaluate({"cough": "yes"}) is True
    assert gate_only.evaluate({"cough": "probably_yes"}) is True
    assert gate_only.evaluate({"cough": "no"}) is False
    assert gate_only.evaluate({}) is False

    both = ddxplus._build_precondition("F", "cough")  # noqa: SLF001
    assert both is not None
    assert both.evaluate({"SEX": "F", "cough": "yes"}) is True
    assert both.evaluate({"SEX": "M", "cough": "yes"}) is False
    assert both.evaluate({"SEX": "F", "cough": "no"}) is False


def test_derive_antecedent_gates_finds_full_coverage_symptom() -> None:
    conditions = {
        "Condition A": ddxplus.ConditionMeta(
            name="Condition A",
            symptom_codes=frozenset({"cough"}),
            antecedent_codes=frozenset({"daycare"}),
        ),
        "Condition B": ddxplus.ConditionMeta(
            name="Condition B",
            symptom_codes=frozenset({"cough"}),
            antecedent_codes=frozenset({"daycare"}),
        ),
        "Condition C": ddxplus.ConditionMeta(
            name="Condition C", symptom_codes=frozenset({"cough"}), antecedent_codes=frozenset()
        ),
    }
    tallies = ddxplus.Tallies(
        cells={
            ("Condition A", "cough"): {"yes": 8.0, "no": 2.0},
            ("Condition B", "cough"): {"yes": 7.0, "no": 3.0},
            ("Condition C", "cough"): {"yes": 9.0, "no": 1.0},
            ("Condition A", "daycare"): {"yes": 5.0, "no": 5.0},
            ("Condition B", "daycare"): {"yes": 4.0, "no": 6.0},
        },
        sex_gates={},
    )

    gates = ddxplus._derive_antecedent_gates(  # noqa: SLF001
        conditions, tallies, antecedent_codes={"daycare"}, symptom_codes={"cough"}
    )

    assert gates == {"daycare": "cough"}


def test_derive_antecedent_gates_leaves_ungated_when_no_full_coverage_symptom() -> None:
    conditions = {
        "Condition A": ddxplus.ConditionMeta(
            name="Condition A",
            symptom_codes=frozenset({"cough"}),
            antecedent_codes=frozenset({"daycare"}),
        ),
        "Condition B": ddxplus.ConditionMeta(
            name="Condition B", symptom_codes=frozenset(), antecedent_codes=frozenset({"daycare"})
        ),
    }
    tallies = ddxplus.Tallies(
        cells={
            ("Condition A", "cough"): {"yes": 8.0, "no": 2.0},
            # Condition B is never tallied for "cough" -- structurally inapplicable
            # there, so "cough" cannot achieve full coverage of daycare's own
            # applicable-condition set.
            ("Condition A", "daycare"): {"yes": 5.0, "no": 5.0},
            ("Condition B", "daycare"): {"yes": 4.0, "no": 6.0},
        },
        sex_gates={},
    )

    gates = ddxplus._derive_antecedent_gates(  # noqa: SLF001
        conditions, tallies, antecedent_codes={"daycare"}, symptom_codes={"cough"}
    )

    assert gates == {}


def test_derive_antecedent_gates_prefers_most_specific_symptom() -> None:
    conditions = {
        "Condition A": ddxplus.ConditionMeta(
            name="Condition A",
            symptom_codes=frozenset({"cough", "pain"}),
            antecedent_codes=frozenset({"daycare"}),
        ),
        "Condition B": ddxplus.ConditionMeta(
            name="Condition B", symptom_codes=frozenset({"pain"}), antecedent_codes=frozenset()
        ),
        "Condition C": ddxplus.ConditionMeta(
            name="Condition C", symptom_codes=frozenset({"pain"}), antecedent_codes=frozenset()
        ),
    }
    tallies = ddxplus.Tallies(
        cells={
            ("Condition A", "cough"): {"yes": 8.0, "no": 2.0},
            ("Condition A", "pain"): {"yes": 8.0, "no": 2.0},
            ("Condition B", "pain"): {"yes": 8.0, "no": 2.0},
            ("Condition C", "pain"): {"yes": 8.0, "no": 2.0},
            ("Condition A", "daycare"): {"yes": 5.0, "no": 5.0},
        },
        sex_gates={},
    )
    # Both "cough" and "pain" are majority findings in Condition A (daycare's
    # only applicable condition), but "pain" is broadly majority (breadth=3)
    # while "cough" is narrower (breadth=1) -- the narrower one is preferred
    # as the more informative, specific gate.
    gates = ddxplus._derive_antecedent_gates(  # noqa: SLF001
        conditions, tallies, antecedent_codes={"daycare"}, symptom_codes={"cough", "pain"}
    )

    assert gates == {"daycare": "cough"}


def test_build_store_adds_sex_attribute_and_seeds_it(tmp_path: Path) -> None:
    (tmp_path / "release_evidences.json").write_text(
        json.dumps({"E_1": {"is_antecedent": False, "data_type": "B", "question_en": "q1"}})
    )
    (tmp_path / "release_conditions.json").write_text(
        json.dumps({"Condition A": {"symptoms": {"E_1": {}}, "antecedents": {}}})
    )
    (tmp_path / "validate.csv").write_text(
        "PATHOLOGY,SEX,EVIDENCES\n"
        "Condition A,F,\"['E_1']\"\n"
        "Condition A,F,\"['E_1']\"\n"
        'Condition A,M,"[]"\n'
    )

    store = ddxplus.build_store(cache_dir=tmp_path)

    assert "SEX" in {a.id for a in store.list_attributes()}
    sex_attr = store.get_attribute("SEX")
    assert sex_attr.value_space == ["M", "F"]
    # Condition A is 2/3 female in the fixture -> F more likely than M.
    sex_cell = store.get_cell("Condition A", "SEX")
    assert sex_cell.mean("F") > sex_cell.mean("M")
    assert sex_cell.provenance[0].source == "SEED:ddxplus"


def test_ddxplus_gating_excludes_the_other_sex() -> None:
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

    # Female-only evidences: any attribute whose precondition CONTAINS a
    # SEX==F clause (identified by clause inspection, not evaluate() -- some
    # of these are antecedents that also carry an independently-derived
    # gate-symptom clause, so evaluate({"SEX": "F"}) alone may correctly be
    # False for them; the AND-combined precondition is still SEX-restricted).
    gated_female = {
        a.id
        for a in store.list_attributes()
        if a.precondition is not None and (ddxplus.SEX_ATTR, {"F"}) in a.precondition.clauses
    }
    # Sanity: the known DDXPlus female-only codes are among the derived gates.
    assert {"E_167", "E_145", "E_163", "E_100"} <= gated_female
    # Attributes gated by SEX alone (no additional antecedent-gate clause) --
    # these are the ones SEX=F alone must fully unlock.
    sex_only_female = {
        a.id
        for a in store.list_attributes()
        if a.id in gated_female and a.precondition is not None and len(a.precondition.clauses) == 1
    }

    male = engine.apply_answer(engine.start_session(SessionMode.GUESS), "SEX", "M")
    male_eligible = {a.id for a in engine.eligible_attributes(male)}
    assert not (gated_female & male_eligible), "female-only evidence eligible despite SEX=M"

    female = engine.apply_answer(engine.start_session(SessionMode.GUESS), "SEX", "F")
    female_eligible = {a.id for a in engine.eligible_attributes(female)}
    assert sex_only_female <= female_eligible, (
        "SEX-only-gated evidence should be eligible for SEX=F"
    )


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
        session = engine.start_session(SessionMode.GUESS)
        while True:
            stop, _why = engine.should_stop(session)
            if stop:
                break
            attr = engine.select_question(session)
            if attr is None:
                break
            cell = store.get_cell(obj.id, attr.id)
            if attr.id == "SEX":
                answer = "F" if cell.mean("F") > cell.mean("M") else "M"
            else:
                answer = "yes" if cell.mean("yes") > cell.mean("no") else "no"
            session = engine.apply_answer(session, attr.id, answer)
        ranked = engine.result(session).ranked
        top3 = [candidate.object_id for candidate in ranked[:3]]
        assert obj.id in top3, f"{obj.id} not in top-3 of its own differential: {top3}"


def _prevalence_store() -> InMemoryStore:
    objects = [Object(id="Condition A"), Object(id="Condition B"), Object(id="Condition C")]
    attributes = [
        Attribute(id="common", value_space=["yes", "no"]),
        Attribute(id="rare", value_space=["yes", "no"]),
        Attribute(id="only_in_a", value_space=["yes", "no"]),
        Attribute(id="SEX", value_space=["M", "F"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    # "common" is a majority (yes > no) finding in all three conditions -- broad.
    for obj_id in ("Condition A", "Condition B", "Condition C"):
        store.put_cell(obj_id, "common", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"]))
        store.put_cell(obj_id, "rare", Cell({"yes": 1.0, "no": 9.0}, value_space=["yes", "no"]))
    # "only_in_a" is only ever observed for Condition A -- structurally
    # inapplicable to B/C, must not dilute its breadth toward the ignorance prior.
    store.put_cell(
        "Condition A", "only_in_a", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"])
    )
    store.put_cell("Condition A", "SEX", Cell({"M": 5.0, "F": 5.0}, value_space=["M", "F"]))
    return store


def test_common_symptoms_ranks_by_average_prevalence() -> None:
    ranked = ddxplus.common_symptoms(_prevalence_store(), top_n=10)

    assert ranked[0] == "common"
    assert "rare" in ranked
    # only_in_a is a majority finding in only one condition (breadth=1); common
    # is a majority finding in all three (breadth=3) -- breadth wins over
    # prevalence-within-one-condition.
    assert ranked.index("only_in_a") < ranked.index("rare")


def test_common_symptoms_ranks_breadth_over_narrow_prevalence() -> None:
    """The bug this metric must avoid: a condition-specific antecedent that's
    near-universal within the ONE rare condition it applies to (e.g. "contact
    with a known Ebola case") must not outrank a genuinely common symptom
    that's merely a majority (not near-100%) across many conditions."""
    objects = [Object(id=f"Condition {c}") for c in "ABCDE"]
    attributes = [
        Attribute(id="broad_moderate", value_space=["yes", "no"]),
        Attribute(id="narrow_extreme", value_space=["yes", "no"]),
    ]
    store = InMemoryStore(objects=objects, attributes=attributes)
    # Majority (yes > no, 60%) in all 5 conditions -- broad but unremarkable per-condition.
    for i in range(5):
        store.put_cell(
            f"Condition {'ABCDE'[i]}",
            "broad_moderate",
            Cell({"yes": 6.0, "no": 4.0}, value_space=["yes", "no"]),
        )
    # Near-universal (99%) but only ever observed for one narrow condition.
    store.put_cell(
        "Condition A", "narrow_extreme", Cell({"yes": 99.0, "no": 1.0}, value_space=["yes", "no"])
    )

    ranked = ddxplus.common_symptoms(store, top_n=10)

    assert ranked.index("broad_moderate") < ranked.index("narrow_extreme")


def test_common_symptoms_excludes_non_binary_attributes() -> None:
    ranked = ddxplus.common_symptoms(_prevalence_store(), top_n=10)

    assert "SEX" not in ranked


def test_common_symptoms_respects_top_n() -> None:
    ranked = ddxplus.common_symptoms(_prevalence_store(), top_n=1)

    assert ranked == ["common"]
