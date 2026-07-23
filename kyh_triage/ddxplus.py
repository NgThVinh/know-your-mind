"""Real-data ingestion from DDXPlus (CC-BY) into an independent kym InMemoryStore.

Downloads and caches the DDXPlus patient-case CSV and its evidence/condition
metadata, tallies per-condition binary yes/no counts plus SEX, derives
sex-based gating, and seeds a fresh store via Learner.seed -- never bulk_put
(CLAUDE.md invariant 6).
See docs/superpowers/specs/2026-07-22-kyh-ddxplus-ingestion-design.md.
"""

import ast
import csv
import json
import os
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from kym.config import LearnerConfig
from kym.learning.learner import Learner
from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.storage.base import KnowledgeStore
from kym.storage.memory import InMemoryStore
from kym.storage.seed import SeedRecord, SeedSource

_BASE_URL = "https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main"
_EVIDENCES_FILE = "release_evidences.json"
_CONDITIONS_FILE = "release_conditions.json"
_PATIENTS_FILE = "validate.csv"
_SOURCE = "SEED:ddxplus"
VALUE_SPACE: list[str] = ["yes", "no"]
SEX_ATTR = "SEX"
SEX_VALUES: tuple[str, str] = ("M", "F")
# ponytail: heuristic sex-gate -- an evidence seen >SEX_GATE_MAX times in one sex
# and <SEX_GATE_MIN in the other is treated as sex-specific. Upgrade path: a proper
# ratio/proportion test if the dataset's balance shifts.
SEX_GATE_MIN = 5.0
SEX_GATE_MAX = 200.0


def default_cache_dir() -> Path:
    """~/.cache/kyh_triage/ddxplus, or $XDG_CACHE_HOME/kyh_triage/ddxplus if set."""
    base = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return base / "kyh_triage" / "ddxplus"


def fetch_file(name: str, cache_dir: Path) -> Path:
    """Return the local cached path for `name`, downloading it first if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / name
    if not dest.exists():
        urllib.request.urlretrieve(f"{_BASE_URL}/{name}", dest)  # noqa: S310
    return dest


@dataclass(frozen=True)
class EvidenceMeta:
    code: str
    question_en: str
    is_antecedent: bool = False


def load_evidences(path: Path) -> dict[str, EvidenceMeta]:
    """Parse release_evidences.json; keep binary evidences (symptoms and antecedents)."""
    raw = json.loads(path.read_text())
    return {
        code: EvidenceMeta(
            code=code, question_en=meta["question_en"], is_antecedent=meta["is_antecedent"]
        )
        for code, meta in raw.items()
        if meta["data_type"] == "B"
    }


@dataclass(frozen=True)
class Tallies:
    """Everything one CSV pass produces: per-(object, attribute) value counts
    (evidences use yes/no; the SEX attribute uses M/F), plus the derived map of
    sex-gated evidence code -> required sex.

    # ponytail: frozen prevents re-assigning `cells`/`sex_gates`, not mutating
    # their dict contents -- fine today (build_store uses the result once,
    # sequentially); revisit if Tallies ever needs to be shared or cached.
    """

    cells: dict[tuple[str, str], dict[str, float]]
    sex_gates: dict[str, str]


@dataclass(frozen=True)
class ConditionMeta:
    name: str
    symptom_codes: frozenset[str]
    antecedent_codes: frozenset[str] = frozenset()

    @property
    def applicable_codes(self) -> frozenset[str]:
        """Symptoms and antecedents together -- the codes this condition can be tallied on."""
        return self.symptom_codes | self.antecedent_codes


def load_conditions(path: Path) -> dict[str, ConditionMeta]:
    """Parse release_conditions.json; keep each condition's own symptom and antecedent codes."""
    raw = json.loads(path.read_text())
    return {
        name: ConditionMeta(
            name=name,
            symptom_codes=frozenset(meta["symptoms"]),
            antecedent_codes=frozenset(meta.get("antecedents", {})),
        )
        for name, meta in raw.items()
    }


def tally_counts(
    csv_path: Path,
    conditions: dict[str, ConditionMeta],
    binary_codes: set[str],
) -> Tallies:
    """One pass over the patient CSV. For each condition, tally yes/no counts for
    its applicable binary evidences (structural inapplicability skipped), tally the
    patient's SEX, and accumulate per-evidence yes-by-sex to derive sex gates."""
    cells: dict[tuple[str, str], dict[str, float]] = {}
    sex_yes: dict[str, dict[str, float]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            condition = conditions.get(row["PATHOLOGY"])
            if condition is None:
                continue
            sex = row["SEX"]
            sex_bucket = cells.setdefault((condition.name, SEX_ATTR), {"M": 0.0, "F": 0.0})
            # ponytail: a SEX value outside M/F is silently dropped from the SEX tally
            # (the dataset only carries M/F today); add an assert here if the CSV
            # schema ever admits a third value.
            if sex in sex_bucket:
                sex_bucket[sex] += 1.0
            applicable = condition.applicable_codes & binary_codes
            present = set(ast.literal_eval(row["EVIDENCES"]))
            for code in applicable:
                bucket = cells.setdefault((condition.name, code), {"yes": 0.0, "no": 0.0})
                if code in present:
                    bucket["yes"] += 1.0
                    seen = sex_yes.setdefault(code, {"M": 0.0, "F": 0.0})
                    if sex in seen:
                        seen[sex] += 1.0
                else:
                    bucket["no"] += 1.0
    return Tallies(cells=cells, sex_gates=_derive_sex_gates(sex_yes))


def _derive_sex_gates(sex_yes: dict[str, dict[str, float]]) -> dict[str, str]:
    """An evidence overwhelmingly present in one sex and near-absent in the other
    is gated to the sex that shows it. See SEX_GATE_MIN/MAX."""
    gates: dict[str, str] = {}
    for code, counts in sex_yes.items():
        m, f = counts["M"], counts["F"]
        if max(m, f) > SEX_GATE_MAX and min(m, f) < SEX_GATE_MIN:
            gates[code] = "F" if f > m else "M"
    return gates


def _build_precondition(required_sex: str | None, gate_symptom: str | None) -> Predicate | None:
    """AND-combine the SEX-gate clause and the antecedent-gate-symptom clause
    -- an attribute can be gated by neither, either, or both."""
    clauses: list[tuple[str, set[str]]] = []
    if required_sex is not None:
        clauses.append((SEX_ATTR, {required_sex}))
    if gate_symptom is not None:
        clauses.append((gate_symptom, {"yes", "probably_yes"}))
    return Predicate(clauses=clauses) if clauses else None


def _derive_antecedent_gates(
    conditions: dict[str, ConditionMeta],
    tallies: Tallies,
    antecedent_codes: set[str],
    symptom_codes: set[str],
) -> dict[str, str]:
    """For each antecedent, find the symptom that's a majority finding
    (yes > no) across EVERY condition the antecedent applies to -- full
    coverage, not partial -- preferring the most globally specific (narrowest
    breadth across all conditions) such symptom, so a broadly common symptom
    like "pain" never wins over a genuinely characteristic one. An antecedent
    with no qualifying symptom is left ungated (existing default: always
    eligible). Verified against real DDXPlus data during design: ~89% of
    antecedents get a clean gate this way (e.g. "daycare attendance" gates
    behind "cough" for the throat/respiratory conditions it applies to)."""

    def is_majority(condition_name: str, code: str) -> bool:
        counts = tallies.cells.get((condition_name, code))
        return counts is not None and counts["yes"] > counts["no"]

    def global_breadth(code: str) -> int:
        return sum(1 for name in conditions if is_majority(name, code))

    gates: dict[str, str] = {}
    for antecedent in antecedent_codes:
        applicable_to = [
            name for name, meta in conditions.items() if antecedent in meta.applicable_codes
        ]
        if not applicable_to:
            continue
        best: tuple[int, str] | None = None
        for symptom in symptom_codes:
            if all(is_majority(name, symptom) for name in applicable_to):
                breadth = global_breadth(symptom)
                if best is None or breadth < best[0]:
                    best = (breadth, symptom)
        if best is not None:
            gates[antecedent] = best[1]
    return gates


class _DDXPlusSeedSource(SeedSource):
    """Turns tallied cell counts into SeedRecords for Learner.seed. Value-agnostic:
    evidence cells carry yes/no, the SEX cell carries M/F -- both flow through here."""

    def __init__(self, cells: dict[tuple[str, str], dict[str, float]]) -> None:
        self._cells = cells

    @property
    def source_tag(self) -> str:
        return _SOURCE

    def iter_records(self) -> Iterable[SeedRecord]:
        for (object_id, code), counts in self._cells.items():
            for value, count in counts.items():
                if count <= 0:
                    continue
                yield SeedRecord(
                    object_id=object_id,
                    attribute_id=code,
                    value=value,
                    weight=count,
                    obs_id=f"ddxplus:{object_id}:{code}:{value}",
                )


def build_store(cache_dir: Path | None = None) -> InMemoryStore:
    """Download (if needed), parse, tally, and seed an independent InMemoryStore from DDXPlus."""
    cache = cache_dir if cache_dir is not None else default_cache_dir()
    evidences = load_evidences(fetch_file(_EVIDENCES_FILE, cache))
    conditions = load_conditions(fetch_file(_CONDITIONS_FILE, cache))
    csv_path = fetch_file(_PATIENTS_FILE, cache)

    binary_codes = set(evidences)
    used_codes = {
        code
        for condition in conditions.values()
        for code in condition.applicable_codes & binary_codes
    }
    tallies = tally_counts(csv_path, conditions, binary_codes)

    antecedent_codes = {code for code in used_codes if evidences[code].is_antecedent}
    symptom_codes = used_codes - antecedent_codes
    antecedent_gates = _derive_antecedent_gates(
        conditions, tallies, antecedent_codes, symptom_codes
    )

    objects = [Object(id=name, labels={"display": name}) for name in conditions]
    attributes = [
        Attribute(
            id=code,
            value_space=list(VALUE_SPACE),
            precondition=_build_precondition(
                tallies.sex_gates.get(code), antecedent_gates.get(code)
            ),
        )
        for code in used_codes
    ]
    attributes.append(Attribute(id=SEX_ATTR, value_space=list(SEX_VALUES)))
    store = InMemoryStore(objects=objects, attributes=attributes)

    learner = Learner(store=store, policy=LearningPolicy(), config=LearnerConfig())
    learner.seed(_DDXPlusSeedSource(tallies.cells))
    return store


def common_symptoms(store: KnowledgeStore, top_n: int = 10) -> list[str]:
    """The top_n binary yes/no attributes that are a MAJORITY finding
    (cell.mean("yes") > cell.mean("no")) across the most conditions --
    breadth across the population of conditions, not prevalence within one
    narrow subset. A condition-specific antecedent (e.g. "contact with a
    known Ebola case") can have very high prevalence *within the single rare
    condition it's observed for* but must not outrank a genuinely common,
    non-specific symptom (fever, cough, pain) that is a majority finding
    across many different conditions -- verified against the real DDXPlus
    data during design (breadth-ranking surfaces pain/dyspnea/cough/smoking/
    fever/nausea; a prevalence-only ranking surfaced narrow antecedents
    instead). Ties broken by summed prevalence for determinism. Excludes SEX
    and any other non-binary attribute. Lets a patient volunteer salient
    symptoms upfront instead of only ever being asked -- the "explicit vs
    implicit" symptom split from docs/kyh-data-sources.md."""
    objects = list(store.list_objects())
    breadth: dict[str, int] = {}
    total_prevalence: dict[str, float] = {}
    for attribute in store.list_attributes():
        if list(attribute.value_space) != VALUE_SPACE:
            continue
        observed = [
            cell
            for cell in (store.get_cell(obj.id, attribute.id) for obj in objects)
            if cell.confidence() > 0
        ]
        if not observed:
            continue
        breadth[attribute.id] = sum(1 for cell in observed if cell.mean("yes") > cell.mean("no"))
        total_prevalence[attribute.id] = sum(cell.mean("yes") for cell in observed)
    ranked = sorted(
        breadth,
        key=lambda attribute_id: (breadth[attribute_id], total_prevalence[attribute_id]),
        reverse=True,
    )
    return ranked[:top_n]
