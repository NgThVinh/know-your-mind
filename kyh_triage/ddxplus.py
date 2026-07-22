"""Real-data ingestion from DDXPlus (CC-BY) into an independent kym InMemoryStore.

Downloads and caches the DDXPlus patient-case CSV and its evidence/condition
metadata, tallies per-condition binary-symptom yes/no counts, and seeds a
fresh store via Learner.update_cell -- never bulk_put (CLAUDE.md invariant 6).
See docs/superpowers/specs/2026-07-22-kyh-ddxplus-ingestion-design.md.
"""

import os
import urllib.request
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
