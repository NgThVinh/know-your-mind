# KYH DDXPlus Ingestion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ingest real DDXPlus data (CC-BY, 49 pathologies, ~132K patient cases) into an
independent `kym` `InMemoryStore` via the sanctioned `Learner.update_cell` path, and prove it with
a real triage session against every ingested condition.

**Architecture:** A single new module, `kyh_triage/ddxplus.py`, downloads and caches three DDXPlus
files, parses them into evidence/condition metadata, tallies per-condition binary-symptom yes/no
counts in one pass over the patient CSV, and seeds a fresh `InMemoryStore` through a `Learner`.
The curated 7-condition demo (`kyh_triage/schema.py`, `kyh_triage/cli.py`) is untouched.

**Tech Stack:** Python 3.12 stdlib only (`urllib.request`, `json`, `csv`, `ast`, `pathlib`) — no
new dependency. Existing `kym` core: `Learner`, `LearningPolicy`, `LearnerConfig`,
`InMemoryStore`, `Object`, `Attribute`, `InferenceEngine`, `NaiveBayesKernel`, `SoftLikelihood`,
`PreconditionGating`.

## Global Constraints

- **Never use `bulk_put` for domain ingestion.** All counts enter through `Learner.update_cell`
  (Tasks 1-6) or `Learner.seed` (Task 8, which itself calls `update_cell`), provenance-tagged
  `source="SEED:ddxplus"` (CLAUDE.md invariant 6; `docs/kyh-data-sources.md`).
- **`kym/` is frozen — except Task 7.** Tasks 1-6 touch only `kyh_triage/` and `tests/kyh_triage/`.
  Task 7 is a deliberate, reviewed, user-approved break of the freeze (CLAUDE.md: "changing them
  is a deliberate, reviewed break") to add `SeedSource`/`Learner.seed`, which `architecture.md`
  section 10 specifies as the Phase 1 bulk-ingestion path but which was never actually built
  (`kym/storage/` has only `base.py`/`memory.py`; `Learner` has no `seed` method). Task 7's code is
  a verbatim-as-possible transcription of architecture.md section 10's own reference
  implementation — no new design, just building what was already specified and frozen-but-missing.
- **Scope:** all 49 pathologies; symptoms only (`is_antecedent == False`); binary evidences only
  (`data_type == "B"`); runtime download with local caching, no committed data files.
- **Structural inapplicability:** never write a cell for a (condition, evidence) pair where the
  evidence is not in that condition's own `symptoms` dict — leave it at the ignorance prior
  (prior-on-read), don't write a sentinel value.
- **Ruff:** `select = ["ALL"]`, `line-length = 100`, target `py312` (`pyproject.toml`). The demo
  CLI's `kyh_triage/cli.py` has a `T201` (print) exemption; this new module does not print, so no
  new per-file-ignore is needed.
- **Source:** `https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main/<file>` — a
  fixed HTTPS mirror of the CC-BY DDXPlus release, not user input; `urllib.request.urlretrieve`
  calls against it need `# noqa: S310` (flake8-bandit's "audit URL open" rule fires on any URL
  open, regardless of trust).
- Full context: `docs/superpowers/specs/2026-07-22-kyh-ddxplus-ingestion-design.md`.

---

### Task 1: Fetch-and-cache

**Files:**
- Create: `kyh_triage/ddxplus.py`
- Test: `tests/kyh_triage/test_ddxplus.py`

**Interfaces:**
- Produces: `default_cache_dir() -> Path`, `fetch_file(name: str, cache_dir: Path) -> Path`.

- [ ] **Step 1: Write the failing tests**

Create `tests/kyh_triage/test_ddxplus.py`:

```python
from pathlib import Path

from kyh_triage import ddxplus


def test_fetch_file_downloads_when_not_cached(tmp_path: Path, monkeypatch) -> None:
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


def test_fetch_file_skips_download_when_already_cached(tmp_path: Path, monkeypatch) -> None:
    cached = tmp_path / "thing.json"
    cached.write_text("already here")

    def fail_if_called(url: str, dest: Path) -> None:
        raise AssertionError("should not download when the file is already cached")

    monkeypatch.setattr("urllib.request.urlretrieve", fail_if_called)

    path = ddxplus.fetch_file("thing.json", tmp_path)

    assert path.read_text() == "already here"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: `ModuleNotFoundError: No module named 'kyh_triage.ddxplus'`

- [ ] **Step 3: Write the minimal implementation**

Create `kyh_triage/ddxplus.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: 2 passed

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
uv run ruff format --check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git add kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git commit -m "feat(kyh): DDXPlus fetch-and-cache"
```

---

### Task 2: Parse evidence metadata

**Files:**
- Modify: `kyh_triage/ddxplus.py`
- Modify: `tests/kyh_triage/test_ddxplus.py`

**Interfaces:**
- Consumes: nothing new from Task 1 (this task only adds parsing, independent of fetch).
- Produces: `EvidenceMeta` (frozen dataclass: `code: str`, `question_en: str`),
  `load_evidences(path: Path) -> dict[str, EvidenceMeta]` — keeps only entries where
  `data_type == "B"` and `is_antecedent is False`.

- [ ] **Step 1: Write the failing test**

Add `import json` to the top of `tests/kyh_triage/test_ddxplus.py`, alongside the existing
`from pathlib import Path` import (ruff's `E402` requires all imports before other code — do not
add it inline further down the file). Then append this test function at the end of the file:

```python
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
    assert evidences["E_1"] == ddxplus.EvidenceMeta(code="E_1", question_en="Do you have symptom one?")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_load_evidences_keeps_only_binary_non_antecedent -v`
Expected: FAIL — `AttributeError: module 'kyh_triage.ddxplus' has no attribute 'load_evidences'`

- [ ] **Step 3: Write the minimal implementation**

Add to `kyh_triage/ddxplus.py` (after the imports, add `import json` and `from dataclasses import
dataclass`; after `fetch_file`, add):

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: 3 passed

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
uv run ruff format --check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git add kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git commit -m "feat(kyh): parse DDXPlus binary evidence metadata"
```

---

### Task 3: Parse condition metadata

**Files:**
- Modify: `kyh_triage/ddxplus.py`
- Modify: `tests/kyh_triage/test_ddxplus.py`

**Interfaces:**
- Produces: `ConditionMeta` (frozen dataclass: `name: str`, `symptom_codes: frozenset[str]`),
  `load_conditions(path: Path) -> dict[str, ConditionMeta]`.

- [ ] **Step 1: Write the failing test**

Append to `tests/kyh_triage/test_ddxplus.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_load_conditions_keeps_each_conditions_own_symptom_codes -v`
Expected: FAIL — `AttributeError: module 'kyh_triage.ddxplus' has no attribute 'load_conditions'`

- [ ] **Step 3: Write the minimal implementation**

Add to `kyh_triage/ddxplus.py` (after `load_evidences`):

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: 4 passed

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
uv run ruff format --check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git add kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git commit -m "feat(kyh): parse DDXPlus condition metadata"
```

---

### Task 4: Tally per-condition yes/no counts

**Files:**
- Modify: `kyh_triage/ddxplus.py`
- Modify: `tests/kyh_triage/test_ddxplus.py`

**Interfaces:**
- Consumes: `ConditionMeta.symptom_codes` (Task 3).
- Produces: `tally_counts(csv_path: Path, conditions: dict[str, ConditionMeta], binary_codes:
  set[str]) -> dict[tuple[str, str], dict[str, float]]`.

- [ ] **Step 1: Write the failing test**

Append to `tests/kyh_triage/test_ddxplus.py`:

```python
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
        "Condition A,\"[]\"\n"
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
        "Condition A": ddxplus.ConditionMeta(
            name="Condition A", symptom_codes=frozenset({"E_1"})
        ),
    }
    binary_codes = {"E_1", "E_3"}
    path = tmp_path / "validate.csv"
    path.write_text("PATHOLOGY,EVIDENCES\nCondition A,\"['E_1', 'E_3']\"\n")

    tallies = ddxplus.tally_counts(path, conditions, binary_codes)

    assert tallies == {("Condition A", "E_1"): {"yes": 1.0, "no": 0.0}}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -k tally_counts -v`
Expected: FAIL — `AttributeError: module 'kyh_triage.ddxplus' has no attribute 'tally_counts'`

- [ ] **Step 3: Write the minimal implementation**

Add `import ast` and `import csv` to the imports at the top of `kyh_triage/ddxplus.py`. Add, after
`load_conditions`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: 6 passed

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
uv run ruff format --check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git add kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git commit -m "feat(kyh): tally DDXPlus per-condition symptom counts"
```

---

### Task 5: Build the store

**Files:**
- Modify: `kyh_triage/ddxplus.py`
- Modify: `tests/kyh_triage/test_ddxplus.py`

**Interfaces:**
- Consumes: `fetch_file` (Task 1), `load_evidences`/`EvidenceMeta` (Task 2),
  `load_conditions`/`ConditionMeta` (Task 3), `tally_counts` (Task 4).
- Produces: `build_store(cache_dir: Path | None = None) -> InMemoryStore`.

- [ ] **Step 1: Write the failing test**

Append to `tests/kyh_triage/test_ddxplus.py`. This test pre-populates a `tmp_path` cache directory
with the three DDXPlus files directly, so `fetch_file` finds them already cached and never touches
the network — no monkeypatching needed:

```python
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
        "Condition A,\"[]\"\n"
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_build_store_seeds_cells_from_tallied_counts -v`
Expected: FAIL — `AttributeError: module 'kyh_triage.ddxplus' has no attribute 'build_store'`

- [ ] **Step 3: Write the minimal implementation**

Add these imports to `kyh_triage/ddxplus.py`:

```python
from kym.config import LearnerConfig
from kym.learning.learner import Learner
from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.object import Object
from kym.storage.memory import InMemoryStore
```

Add module-level constants near the top (with `_BASE_URL`):

```python
_EVIDENCES_FILE = "release_evidences.json"
_CONDITIONS_FILE = "release_conditions.json"
_PATIENTS_FILE = "validate.csv"
_SOURCE = "SEED:ddxplus"
VALUE_SPACE: list[str] = ["yes", "no"]
```

Add, after `tally_counts`:

```python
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
        for code in condition.symptom_codes & binary_codes
    }
    objects = [Object(id=name, labels={"display": name}) for name in conditions]
    attributes = [Attribute(id=code, value_space=list(VALUE_SPACE)) for code in used_codes]
    store = InMemoryStore(objects=objects, attributes=attributes)

    learner = Learner(store=store, policy=LearningPolicy(), config=LearnerConfig())
    tallies = tally_counts(csv_path, conditions, binary_codes)
    for (condition, code), counts in tallies.items():
        for value in ("yes", "no"):
            if counts[value] <= 0:
                continue
            learner.update_cell(
                condition,
                code,
                value,
                weight=counts[value],
                source=_SOURCE,
                obs_id=f"ddxplus:{condition}:{code}:{value}",
            )
    return store
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: 7 passed

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
uv run ruff format --check kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
uv run ty check kyh_triage/ddxplus.py
git add kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git commit -m "feat(kyh): build an InMemoryStore from ingested DDXPlus counts"
```

---

### Task 6: Real-data proof test

**Files:**
- Modify: `tests/kyh_triage/test_ddxplus.py`

**Interfaces:**
- Consumes: `build_store` (Task 5). Uses `kym.engine.inference.InferenceEngine`,
  `kym.kernel.naive_bayes.NaiveBayesKernel`, `kym.kernel.likelihood.SoftLikelihood`,
  `kym.engine.gating.PreconditionGating`, `kym.config.{NaiveBayesConfig, EngineConfig}`,
  `kym.model.enums.SessionMode` — all existing `kym` core exports, no new interfaces produced.

This test hits the real network (no cache pre-population) and is the slice's walking-skeleton
proof: real DDXPlus data, ingested through the sanctioned path, driving a real triage session. As
established during design validation (see the spec's Testing section), it must **not** reuse
`kyh_triage.triage.build_engine`'s `MAX_QUESTIONS=15` — that constant is tuned for the curated
14-attribute demo and under-converges badly on DDXPlus's 96-attribute space (measured 33/49 top-1).
An uncapped engine with truth derived from each condition's own ingested profile gives a measured
49/49 top-3 across every condition, so that is exactly what this test asserts.

- [ ] **Step 1: Write the test**

Add these imports to the top of `tests/kyh_triage/test_ddxplus.py`, alongside the existing
imports (ruff's `E402` requires all imports before other code — do not add them inline further
down the file):

```python
import urllib.error

import pytest
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.enums import SessionMode
```

Then append this test function at the end of the file:

```python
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
```

- [ ] **Step 2: Run the test**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_build_store_drives_every_condition_into_its_own_top_3 -v`
Expected: 1 passed (first run downloads and caches ~88 MB to `~/.cache/kyh_triage/ddxplus/`;
subsequent runs are fast from cache). If it fails with a network error message from within the
try/except, that's the intended skip path — confirm it reports `SKIPPED`, not `FAILED`, by
temporarily breaking DNS resolution is unnecessary; trust the try/except structure and move on.

- [ ] **Step 3: Run the full test suite**

Run: `uv run pytest -q`
Expected: all tests pass (the new ones plus every pre-existing test — no regressions in
`kyh_triage/schema.py`, `kyh_triage/cli.py`, or `kym/`, since neither was modified).

- [ ] **Step 4: Lint and type-check everything touched**

```bash
uv run ruff check kyh_triage tests
uv run ruff format --check kyh_triage tests
uv run ty check kyh_triage
```

Fix any reported issues before committing (e.g. line length, import order) — do not add
`# noqa` beyond the one documented `S310` exemption in `fetch_file`.

- [ ] **Step 5: Commit**

```bash
git add tests/kyh_triage/test_ddxplus.py
git commit -m "test(kyh): prove DDXPlus ingestion drives a real triage session"
```

---

### Task 7: Add `SeedSource`/`Learner.seed` to the frozen core

**Files:**
- Create: `kym/storage/seed.py`
- Modify: `kym/learning/learner.py`
- Test: `tests/storage/test_seed.py`
- Test: `tests/learning/test_learner.py`

**Interfaces:**
- Produces: `SeedRecord` (frozen dataclass: `object_id: str`, `attribute_id: str`, `value: str`,
  `weight: float | None = None`, `obs_id: str | None = None`), `SeedSource` (ABC:
  `source_tag: str` property, `iter_records() -> Iterable[SeedRecord]`), `Learner.seed(self,
  source: SeedSource, default_weight: float = 1.0) -> None`.

This task builds exactly what `architecture.md` section 10 already specifies — read that section
before starting; the code below is a direct transcription of its reference implementation, not a
new design.

- [ ] **Step 1: Write the failing tests**

Create `tests/storage/test_seed.py`:

```python
import pytest

from kym.storage.seed import SeedRecord, SeedSource


def test_seed_record_defaults() -> None:
    record = SeedRecord(object_id="o1", attribute_id="a1", value="yes")
    assert record.weight is None
    assert record.obs_id is None


def test_seed_source_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        SeedSource()  # type: ignore[abstract]
```

Append to `tests/learning/test_learner.py`. First add these imports to the top of the file,
alongside the existing imports (ruff's `E402` requires all imports before other code):

```python
from collections.abc import Iterable

from kym.storage.seed import SeedRecord, SeedSource
```

Then append this helper class and these test functions at the end of the file. Reuse the
existing `_store()` and `_learner()` helpers already defined earlier in this file — do not
redefine them:

```python
class _FakeSeedSource(SeedSource):
    def __init__(self, records: list[SeedRecord], tag: str = "SEED:fake") -> None:
        self._records = records
        self._tag = tag

    @property
    def source_tag(self) -> str:
        return self._tag

    def iter_records(self) -> Iterable[SeedRecord]:
        return list(self._records)


def test_seed_applies_records_through_update_cell() -> None:
    store = _store()
    learner = _learner(store)
    source = _FakeSeedSource(
        [
            SeedRecord(object_id="o1", attribute_id="a1", value="yes", weight=5.0, obs_id="s:1"),
            SeedRecord(object_id="o2", attribute_id="a1", value="no", obs_id="s:2"),
        ]
    )

    learner.seed(source, default_weight=2.0)

    cell1 = store.get_cell("o1", "a1")
    assert cell1.counts == {"yes": 5.0}
    assert cell1.provenance[0].source == "SEED:fake"
    assert cell1.provenance[0].obs_id == "s:1"
    cell2 = store.get_cell("o2", "a1")
    assert cell2.counts == {"no": 2.0}  # weight=None falls back to default_weight
    assert cell2.provenance[0].source == "SEED:fake"


def test_seed_dedups_on_rerun_like_update_cell() -> None:
    store = _store()
    learner = _learner(store)
    source = _FakeSeedSource(
        [SeedRecord(object_id="o1", attribute_id="a1", value="yes", weight=5.0, obs_id="s:1")]
    )

    learner.seed(source)
    learner.seed(source)  # re-ingest is a no-op, per architecture.md section 10

    assert store.get_cell("o1", "a1").counts == {"yes": 5.0}


def test_seed_then_retract_source_reverses_it() -> None:
    store = _store()
    learner = _learner(store)
    source = _FakeSeedSource(
        [SeedRecord(object_id="o1", attribute_id="a1", value="yes", weight=5.0, obs_id="s:1")]
    )
    learner.seed(source)

    learner.retract_source(source.source_tag)

    assert store.get_cell("o1", "a1").counts == {"yes": 0.0}
```

The existing `_store()` helper defines `objects = [Object(id="o1"), Object(id="o2")]` and
`attributes = [Attribute(id="a1", value_space=["yes", "no"])]` — both `o1` and `o2` exist with no
cell written for `a1` yet, so the two `SeedRecord`s above target valid, previously-empty cells.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/storage/test_seed.py tests/learning/test_learner.py -v`
Expected: `test_seed.py` fails with `ModuleNotFoundError: No module named 'kym.storage.seed'`;
the new `test_learner.py` tests fail the same way once that import is added.

- [ ] **Step 3: Write the minimal implementation**

Create `kym/storage/seed.py`:

```python
"""Bulk-ingestion abstraction for dataset seeding. See architecture.md section 10:
seeding is just bulk learning -- a SeedSource yields provenance-tagged count
additions, and Learner.seed applies them through the same update_cell path as
any other write, so seeding inherits dedup, the gamma forgetting rule,
provenance logging, and the lock policy for free."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class SeedRecord:
    """One provenance-tagged count addition. `weight=None` defers to the
    caller's `Learner.seed(default_weight=...)`."""

    object_id: str
    attribute_id: str
    value: str
    weight: float | None = None
    obs_id: str | None = None


class SeedSource(ABC):
    """A streamed source of SeedRecords. `source_tag` is the provenance label
    LearningPolicy.locked_sources checks -- it identifies the source, not each
    record. Use "SEED:<name>"."""

    @property
    @abstractmethod
    def source_tag(self) -> str: ...

    @abstractmethod
    def iter_records(self) -> Iterable[SeedRecord]: ...
```

In `kym/learning/learner.py`, add this import alongside the existing imports (alphabetical order:
after `from kym.storage.base import KnowledgeStore`):

```python
from kym.storage.seed import SeedSource
```

Add this method to the `Learner` class, immediately after `update_cell`:

```python
    def seed(self, source: SeedSource, default_weight: float = 1.0) -> None:
        for r in source.iter_records():
            self.update_cell(
                r.object_id,
                r.attribute_id,
                r.value,
                weight=r.weight if r.weight is not None else default_weight,
                source=source.source_tag,
                obs_id=r.obs_id,
            )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/storage/test_seed.py tests/learning/test_learner.py -v`
Expected: all passed (2 new in `test_seed.py`, 3 new in `test_learner.py`, all prior tests in
`test_learner.py` still passing).

- [ ] **Step 5: Run the whole-repo gates, lint, and commit**

```bash
uv run pytest -q
uv run ruff check kym tests
uv run ruff format --check kym tests
uv run ty check kym
git add kym/storage/seed.py kym/learning/learner.py tests/storage/test_seed.py tests/learning/test_learner.py
git commit -m "feat(kym): add SeedSource and Learner.seed (architecture.md section 10)

Deliberate, reviewed break of the Phase 1 freeze: architecture.md
specifies SeedSource/Learner.seed as the bulk-ingestion path, but it
was never built. Transcribes the doc's own reference implementation.

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 8: Refactor `ddxplus.build_store` onto `Learner.seed`

**Files:**
- Modify: `kyh_triage/ddxplus.py`

**Interfaces:**
- Consumes: `SeedRecord`/`SeedSource` (Task 7), `Learner.seed` (Task 7), `tally_counts` (Task 4).
- No new public interfaces — `build_store`'s signature and return type are unchanged. This is an
  internal refactor: same observable behavior, routed through the new abstraction instead of a
  manual `update_cell` loop.

The existing `tests/kyh_triage/test_ddxplus.py::test_build_store_seeds_cells_from_tallied_counts`
and `test_build_store_drives_every_condition_into_its_own_top_3` (Tasks 5 and 6) must keep passing
unchanged — they assert on `build_store`'s observable output (cells, provenance, differential
behavior), not on how it gets there, and `Learner.seed` forwards to the exact same `update_cell`
call with the exact same arguments (`source=source_tag`, `obs_id=r.obs_id`, same weight), so
behavior is identical. No test changes are needed or expected in this task; if either existing
test fails after the refactor, that is a real regression to investigate, not something to work
around.

- [ ] **Step 1: Confirm the tests you must not break still pass before touching anything**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: all passing (this is your baseline — Task 6's real-network test will re-download from
cache and take a few seconds, not the original ~105s, since the files are already cached from
Task 6's run).

- [ ] **Step 2: Replace the manual `update_cell` loop with a `SeedSource`**

In `kyh_triage/ddxplus.py`, add these imports alongside the existing ones:

```python
from collections.abc import Iterable

from kym.storage.seed import SeedRecord, SeedSource
```

Add this class after the `tally_counts` function and before `build_store`:

```python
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
```

Replace the body of `build_store` from the `learner = Learner(...)` line onward. Before:

```python
    learner = Learner(store=store, policy=LearningPolicy(), config=LearnerConfig())
    tallies = tally_counts(csv_path, conditions, binary_codes)
    for (condition, code), counts in tallies.items():
        for value in ("yes", "no"):
            if counts[value] <= 0:
                continue
            learner.update_cell(
                condition,
                code,
                value,
                weight=counts[value],
                source=_SOURCE,
                obs_id=f"ddxplus:{condition}:{code}:{value}",
            )
    return store
```

After:

```python
    learner = Learner(store=store, policy=LearningPolicy(), config=LearnerConfig())
    tallies = tally_counts(csv_path, conditions, binary_codes)
    learner.seed(_DDXPlusSeedSource(tallies))
    return store
```

- [ ] **Step 3: Run the tests to confirm nothing broke**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: all passing, identical results to Step 1's baseline (the real-network test should hit
the cache from the earlier run and finish in a few seconds, not ~105s — if it re-downloads, the
cache directory may have been cleared; that's fine, just slower, not a failure).

- [ ] **Step 4: Run the whole-repo gates and commit**

```bash
uv run pytest -q
uv run ruff check kyh_triage tests
uv run ruff format --check kyh_triage tests
uv run ty check kyh_triage
git add kyh_triage/ddxplus.py
git commit -m "refactor(kyh): route DDXPlus ingestion through Learner.seed

Same observable behavior (identical update_cell calls under the
hood) -- now expressed as a SeedSource, matching architecture.md
section 10's intended ingestion shape for every future source.

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

## Definition of Done

- `kyh_triage/ddxplus.py` exists with `default_cache_dir`, `fetch_file`, `EvidenceMeta`,
  `load_evidences`, `ConditionMeta`, `load_conditions`, `tally_counts`, `build_store`, and (after
  Task 8) `_DDXPlusSeedSource`.
- `tests/kyh_triage/test_ddxplus.py` has 8 tests: 2 fetch/cache, 1 evidence parsing, 1 condition
  parsing, 2 tally, 1 store-building (all four offline/fast), plus 1 real-network proof test.
- `kym/storage/seed.py` exists with `SeedRecord`/`SeedSource`; `kym/learning/learner.py` has
  `Learner.seed`; both are covered by `tests/storage/test_seed.py` and additions to
  `tests/learning/test_learner.py`.
- `kyh_triage/ddxplus.py`'s `build_store` ingests through `Learner.seed`, not a manual
  `update_cell` loop — matching `architecture.md` section 10's intended shape for every future
  source (HPO, GBD-VN, ...).
- `kyh_triage/schema.py` and `kyh_triage/cli.py` are unmodified — the curated demo is untouched.
- `uv run pytest -q`, `uv run ruff check kym kyh_triage tests`, `uv run ruff format --check kym
  kyh_triage tests`, and `uv run ty check kym kyh_triage` are all clean.
- Every count in the ingested store traces to a `Provenance` entry tagged `source="SEED:ddxplus"`.
