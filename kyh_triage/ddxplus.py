"""Real-data ingestion from DDXPlus (CC-BY) into an independent kym InMemoryStore.

Downloads and caches the DDXPlus patient-case CSV and its evidence/condition
metadata, tallies per-condition binary-symptom yes/no counts, and seeds a
fresh store via Learner.update_cell -- never bulk_put (CLAUDE.md invariant 6).
See docs/superpowers/specs/2026-07-22-kyh-ddxplus-ingestion-design.md.
"""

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
