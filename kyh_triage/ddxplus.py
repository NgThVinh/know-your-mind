"""Real-data ingestion from DDXPlus (CC-BY) into an independent kym InMemoryStore.

Downloads and caches the DDXPlus patient-case CSV and its evidence/condition
metadata, tallies per-condition binary-symptom yes/no counts, and seeds a
fresh store via Learner.update_cell -- never bulk_put (CLAUDE.md invariant 6).
See docs/superpowers/specs/2026-07-22-kyh-ddxplus-ingestion-design.md.
"""

import ast
import csv
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_BASE_URL = "https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main"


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
    """Parse release_evidences.json; keep only binary, non-antecedent evidences."""
    raw = json.loads(path.read_text())
    return {
        code: EvidenceMeta(code=code, question_en=meta["question_en"])
        for code, meta in raw.items()
        if meta["data_type"] == "B" and not meta["is_antecedent"]
    }


@dataclass(frozen=True)
class ConditionMeta:
    name: str
    symptom_codes: frozenset[str]


def load_conditions(path: Path) -> dict[str, ConditionMeta]:
    """Parse release_conditions.json; keep each condition's own symptom evidence codes."""
    raw = json.loads(path.read_text())
    return {
        name: ConditionMeta(name=name, symptom_codes=frozenset(meta["symptoms"]))
        for name, meta in raw.items()
    }


def tally_counts(
    csv_path: Path,
    conditions: dict[str, ConditionMeta],
    binary_codes: set[str],
) -> dict[tuple[str, str], dict[str, float]]:
    """One pass over the patient CSV: for each condition, tally yes/no counts for
    evidences applicable to that condition (its own binary symptom codes).
    Evidences not in a condition's own symptom_codes are never tallied for it --
    structural inapplicability, left at the ignorance prior on read."""
    tallies: dict[tuple[str, str], dict[str, float]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            condition = conditions.get(row["PATHOLOGY"])
            if condition is None:
                continue
            applicable = condition.symptom_codes & binary_codes
            if not applicable:
                continue
            present = set(ast.literal_eval(row["EVIDENCES"]))
            for code in applicable:
                bucket = tallies.setdefault((condition.name, code), {"yes": 0.0, "no": 0.0})
                bucket["yes" if code in present else "no"] += 1.0
    return tallies
