"""Real-data ingestion from DDXPlus (CC-BY) into an independent kym InMemoryStore.

Downloads and caches the DDXPlus patient-case CSV and its evidence/condition
metadata, tallies per-condition binary-symptom yes/no counts, and seeds a
fresh store via Learner.seed -- never bulk_put (CLAUDE.md invariant 6).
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
from kym.storage.memory import InMemoryStore
from kym.storage.seed import SeedRecord, SeedSource

_BASE_URL = "https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main"
_EVIDENCES_FILE = "release_evidences.json"
_CONDITIONS_FILE = "release_conditions.json"
_PATIENTS_FILE = "validate.csv"
_SOURCE = "SEED:ddxplus"
VALUE_SPACE: list[str] = ["yes", "no"]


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


def load_evidences(path: Path) -> dict[str, EvidenceMeta]:
    """Parse release_evidences.json; keep binary evidences (symptoms and antecedents)."""
    raw = json.loads(path.read_text())
    return {
        code: EvidenceMeta(code=code, question_en=meta["question_en"])
        for code, meta in raw.items()
        if meta["data_type"] == "B"
    }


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
) -> dict[tuple[str, str], dict[str, float]]:
    """One pass over the patient CSV: for each condition, tally yes/no counts for
    evidences applicable to that condition (its own applicable_codes -- symptoms
    and antecedents). Evidences not in a condition's own applicable_codes are
    never tallied for it -- structural inapplicability, left at the ignorance
    prior on read."""
    tallies: dict[tuple[str, str], dict[str, float]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            condition = conditions.get(row["PATHOLOGY"])
            if condition is None:
                continue
            applicable = condition.applicable_codes & binary_codes
            if not applicable:
                continue
            present = set(ast.literal_eval(row["EVIDENCES"]))
            for code in applicable:
                bucket = tallies.setdefault((condition.name, code), {"yes": 0.0, "no": 0.0})
                bucket["yes" if code in present else "no"] += 1.0
    return tallies


class _DDXPlusSeedSource(SeedSource):
    """Turns tally_counts's output into SeedRecords for Learner.seed."""

    def __init__(self, tallies: dict[tuple[str, str], dict[str, float]]) -> None:
        self._tallies = tallies

    @property
    def source_tag(self) -> str:
        return _SOURCE

    def iter_records(self) -> Iterable[SeedRecord]:
        for (condition, code), counts in self._tallies.items():
            for value in ("yes", "no"):
                if counts[value] <= 0:
                    continue
                yield SeedRecord(
                    object_id=condition,
                    attribute_id=code,
                    value=value,
                    weight=counts[value],
                    obs_id=f"ddxplus:{condition}:{code}:{value}",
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
    objects = [Object(id=name, labels={"display": name}) for name in conditions]
    attributes = [Attribute(id=code, value_space=list(VALUE_SPACE)) for code in used_codes]
    store = InMemoryStore(objects=objects, attributes=attributes)

    learner = Learner(store=store, policy=LearningPolicy(), config=LearnerConfig())
    tallies = tally_counts(csv_path, conditions, binary_codes)
    learner.seed(_DDXPlusSeedSource(tallies))
    return store
