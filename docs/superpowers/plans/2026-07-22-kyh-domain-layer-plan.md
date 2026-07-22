# KYH Domain Layer (Part A) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the DDXPlus ingestion with antecedents and a scored SEX attribute, and drive the core's `PreconditionGating` end-to-end via data-derived demographic gating.

**Architecture:** All work lives in `kyh_triage/ddxplus.py` (the app), its tests, and `kyh_triage/cli.py`. The frozen `kym/` core is untouched — SEX becomes a normal store `Attribute`, sex-specific evidences carry a `Predicate` precondition over the answer history, and the existing `Learner.seed`/`SeedSource` path seeds the extra counts unchanged.

**Tech Stack:** Python 3.12+, stdlib only (`csv`, `json`, `ast`, `urllib`), `pytest`, `ruff`, `ty`. Run everything with `uv run`.

**Scope:** This plan is **Part A** of the combined spec `docs/superpowers/specs/2026-07-22-kyh-domain-kernel-hpo-design.md`. Part B (noisy-OR kernel) and Part C (HPO) are independent slices and get their own plans when they start.

## Global Constraints

- **`kym/` is frozen** — no file under `kym/` may be modified. All changes are in `kyh_triage/`.
- **Never hard-eliminate** (invariant 4) — gating only declines to *ask*; it never zeroes a candidate's probability.
- **Counts, not params** (invariant 3) — seed raw Dirichlet counts only; no kernel-specific state in storage.
- **Provenance on every write** (invariant 6) — every seeded count keeps `source == "SEED:ddxplus"` and an `obs_id` for idempotent re-ingest.
- **Dependency direction** (invariant 2) — `kyh_triage` imports from `kym`, never the reverse.
- **The DDXPlus symptom hierarchy is out of scope** — gating is driven by demographics only (spec Part A "Scope decision").
- All gates clean before each commit: `uv run pytest`, `uv run ruff check`, `uv run ruff format --check`, `uv run ty check`.

---

### Task A1: Ingest antecedents

**Files:**
- Modify: `kyh_triage/ddxplus.py`
- Test: `tests/kyh_triage/test_ddxplus.py`

**Interfaces:**
- Consumes: existing `EvidenceMeta(code, question_en)`, `tally_counts`, `build_store`.
- Produces: `load_evidences` now keeps binary evidences **including antecedents**; `ConditionMeta(name, symptom_codes, antecedent_codes=frozenset())` with a `applicable_codes` property = `symptom_codes | antecedent_codes`; `tally_counts` and `build_store` tally/attribute the union.

- [ ] **Step 1: Rewrite the evidence-filter test to keep antecedents**

Replace the whole `test_load_evidences_keeps_only_binary_non_antecedent` function (lines 56-87) with:

```python
def test_load_evidences_keeps_binary_including_antecedents(tmp_path: Path) -> None:
    raw = {
        "E_1": {"is_antecedent": False, "data_type": "B", "question_en": "Do you have symptom one?"},
        "E_2": {"is_antecedent": False, "data_type": "B", "question_en": "Do you have symptom two?"},
        "E_3": {"is_antecedent": True, "data_type": "B", "question_en": "Antecedent question"},
        "E_4": {"is_antecedent": False, "data_type": "M", "question_en": "Multi-choice question"},
    }
    path = tmp_path / "release_evidences.json"
    path.write_text(json.dumps(raw))

    evidences = ddxplus.load_evidences(path)

    # antecedent E_3 is now kept (binary); only the multi-choice E_4 is dropped.
    assert set(evidences) == {"E_1", "E_2", "E_3"}
    assert evidences["E_1"] == ddxplus.EvidenceMeta(code="E_1", question_en="Do you have symptom one?")
```

- [ ] **Step 2: Run it, verify it fails**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_load_evidences_keeps_binary_including_antecedents -v`
Expected: FAIL — `E_3` missing from the set (current filter drops antecedents).

- [ ] **Step 3: Widen the `load_evidences` filter**

In `kyh_triage/ddxplus.py`, change the comprehension condition in `load_evidences` from:

```python
        if meta["data_type"] == "B" and not meta["is_antecedent"]
```
to:
```python
        if meta["data_type"] == "B"
```

And update the docstring line to: `"""Parse release_evidences.json; keep binary evidences (symptoms and antecedents)."""`

- [ ] **Step 4: Run it, verify it passes**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_load_evidences_keeps_binary_including_antecedents -v`
Expected: PASS.

- [ ] **Step 5: Update the condition-parsing test to assert antecedent codes**

Replace the whole `test_load_conditions_keeps_each_conditions_own_symptom_codes` function (lines 90-111) with:

```python
def test_load_conditions_keeps_symptoms_and_antecedents(tmp_path: Path) -> None:
    raw = {
        "Condition A": {"symptoms": {"E_1": {}, "E_2": {}}, "antecedents": {"E_9": {}}, "severity": 2},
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
```

- [ ] **Step 6: Run it, verify it fails**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_load_conditions_keeps_symptoms_and_antecedents -v`
Expected: FAIL — `ConditionMeta` has no `antecedent_codes`.

- [ ] **Step 7: Add `antecedent_codes` + `applicable_codes` to `ConditionMeta` and populate it**

In `kyh_triage/ddxplus.py`, replace the `ConditionMeta` dataclass and `load_conditions` with:

```python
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
```

- [ ] **Step 8: Run it, verify it passes**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_load_conditions_keeps_symptoms_and_antecedents -v`
Expected: PASS.

- [ ] **Step 9: Add a test that antecedent codes are tallied**

Add this test function to `tests/kyh_triage/test_ddxplus.py` (after the existing tally tests):

```python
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
    path.write_text("PATHOLOGY,EVIDENCES\nCondition A,\"['E_1', 'E_9']\"\nCondition A,\"['E_1']\"\n")

    tallies = ddxplus.tally_counts(path, conditions, binary_codes)

    # E_9 is an antecedent but still tallied: present once, absent once.
    assert tallies[("Condition A", "E_9")] == {"yes": 1.0, "no": 1.0}
```

- [ ] **Step 10: Run it, verify it fails**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_tally_counts_tallies_antecedent_codes -v`
Expected: FAIL — `tally_counts` only intersects `symptom_codes`, so `E_9` is never tallied (KeyError on the assert).

- [ ] **Step 11: Tally and attribute the union of symptoms + antecedents**

In `kyh_triage/ddxplus.py`, in `tally_counts` change:
```python
            applicable = condition.symptom_codes & binary_codes
```
to:
```python
            applicable = condition.applicable_codes & binary_codes
```

In `build_store`, change the `used_codes` comprehension:
```python
    used_codes = {
        code for condition in conditions.values() for code in condition.symptom_codes & binary_codes
    }
```
to:
```python
    used_codes = {
        code for condition in conditions.values() for code in condition.applicable_codes & binary_codes
    }
```

- [ ] **Step 12: Run the full ddxplus test file, verify green**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: all PASS (the network integration test may `SKIP` if offline).

- [ ] **Step 13: Gates + commit**

```bash
uv run ruff check kyh_triage tests && uv run ruff format --check . && uv run ty check
git add kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git commit -m "feat(kyh): ingest DDXPlus antecedents alongside symptoms"
```

---

### Task A2: SEX as a scored attribute + demographic gating

**Files:**
- Modify: `kyh_triage/ddxplus.py`
- Test: `tests/kyh_triage/test_ddxplus.py`

**Interfaces:**
- Consumes: `ConditionMeta.applicable_codes`, `SeedRecord`, `SeedSource`, `Predicate`.
- Produces: module constants `SEX_ATTR = "SEX"`, `SEX_VALUES = ("M", "F")`; a `Tallies(cells, sex_gates)` frozen dataclass returned by `tally_counts(csv_path, conditions, binary_codes) -> Tallies`; a pure `_derive_sex_gates(sex_yes: dict[str, dict[str, float]]) -> dict[str, str]`; `_sex_precondition(required_sex: str | None) -> Predicate | None`; `build_store` adds a scored `SEX` attribute and applies sex preconditions to gated evidences.

- [ ] **Step 1: Add the import**

In `kyh_triage/ddxplus.py`, add to the `kym.model` imports:
```python
from kym.model.predicate import Predicate
```

- [ ] **Step 2: Write failing tests for the SEX tally, gate derivation, and precondition helper**

First, **update the two existing tally tests** so they read `.cells` and carry a `SEX` column (the CSV now needs one). Replace `test_tally_counts_counts_present_and_applicable_absent_evidences` (lines 114-140) with:

```python
def test_tally_counts_counts_present_and_applicable_absent_evidences(tmp_path: Path) -> None:
    conditions = {
        "Condition A": ddxplus.ConditionMeta(name="Condition A", symptom_codes=frozenset({"E_1", "E_2"})),
        "Condition B": ddxplus.ConditionMeta(name="Condition B", symptom_codes=frozenset({"E_2", "E_3"})),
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
```

Replace `test_tally_counts_skips_evidences_not_applicable_to_the_condition` (lines 143-155) with:

```python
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
```

Also update `test_tally_counts_tallies_antecedent_codes` (from Task A1) to the new column + `.cells` access:

```python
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
    path.write_text("PATHOLOGY,SEX,EVIDENCES\nCondition A,M,\"['E_1', 'E_9']\"\nCondition A,F,\"['E_1']\"\n")

    cells = ddxplus.tally_counts(path, conditions, binary_codes).cells

    assert cells[("Condition A", "E_9")] == {"yes": 1.0, "no": 1.0}
```

Also **update the existing `test_build_store_seeds_cells_from_tallied_counts`** (its CSV needs a `SEX` column or `tally_counts` will `KeyError`, and its attribute-set assertion must include `SEX`). Replace its `validate.csv` write and its attribute assertion:

Change the CSV write to:
```python
    (tmp_path / "validate.csv").write_text(
        "PATHOLOGY,SEX,EVIDENCES\n"
        "Condition A,M,\"['E_1']\"\n"
        "Condition A,F,\"['E_2']\"\n"
        'Condition A,M,"[]"\n'
        "Condition B,F,\"['E_2', 'E_3']\"\n"
    )
```
Change the attribute-set assertion to include SEX:
```python
    assert {a.id for a in store.list_attributes()} == {"E_1", "E_2", "E_3", "SEX"}
```
(The `.mean`/provenance assertions in that test are unaffected — the evidence cells are unchanged.)

Then add three new tests:

```python
def test_derive_sex_gates_gates_single_sex_evidence() -> None:
    sex_yes = {
        "E_preg": {"M": 0.0, "F": 900.0},   # female-only -> gate to F
        "E_common": {"M": 500.0, "F": 480.0},  # both sexes -> not gated
        "E_prostate": {"M": 700.0, "F": 2.0},  # male-only -> gate to M
    }

    gates = ddxplus._derive_sex_gates(sex_yes)

    assert gates == {"E_preg": "F", "E_prostate": "M"}


def test_sex_precondition_builds_predicate() -> None:
    assert ddxplus._sex_precondition(None) is None
    pred = ddxplus._sex_precondition("F")
    assert pred is not None
    assert pred.evaluate({"SEX": "F"}) is True
    assert pred.evaluate({"SEX": "M"}) is False


def test_build_store_adds_sex_attribute_and_seeds_it(tmp_path: Path) -> None:
    (tmp_path / "release_evidences.json").write_text(
        json.dumps({"E_1": {"is_antecedent": False, "data_type": "B", "question_en": "q1"}})
    )
    (tmp_path / "release_conditions.json").write_text(
        json.dumps({"Condition A": {"symptoms": {"E_1": {}}, "antecedents": {}}})
    )
    (tmp_path / "validate.csv").write_text(
        "PATHOLOGY,SEX,EVIDENCES\nCondition A,F,\"['E_1']\"\nCondition A,F,\"['E_1']\"\nCondition A,M,\"[]\"\n"
    )

    store = ddxplus.build_store(cache_dir=tmp_path)

    assert "SEX" in {a.id for a in store.list_attributes()}
    sex_attr = store.get_attribute("SEX")
    assert sex_attr.value_space == ["M", "F"]
    # Condition A is 2/3 female in the fixture -> F more likely than M.
    sex_cell = store.get_cell("Condition A", "SEX")
    assert sex_cell.mean("F") > sex_cell.mean("M")
    assert sex_cell.provenance[0].source == "SEED:ddxplus"
```

- [ ] **Step 3: Run the new/updated tests, verify they fail**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -k "tally or sex or build_store_adds" -v`
Expected: FAIL — `tally_counts` returns a dict (no `.cells`), `_derive_sex_gates`/`_sex_precondition` don't exist, no `SEX` attribute.

- [ ] **Step 4: Implement `Tallies`, the SEX tally, gate derivation, precondition, generalized SeedSource, and store wiring**

In `kyh_triage/ddxplus.py`:

Add constants near the top (after `VALUE_SPACE`):

```python
SEX_ATTR = "SEX"
SEX_VALUES: tuple[str, str] = ("M", "F")
# ponytail: heuristic sex-gate -- an evidence seen >SEX_GATE_MAX times in one sex
# and <SEX_GATE_MIN in the other is treated as sex-specific. Upgrade path: a proper
# ratio/proportion test if the dataset's balance shifts.
SEX_GATE_MIN = 5.0
SEX_GATE_MAX = 200.0
```

Add the `Tallies` dataclass (after `ConditionMeta`):

```python
@dataclass(frozen=True)
class Tallies:
    """Everything one CSV pass produces: per-(object, attribute) value counts
    (evidences use yes/no; the SEX attribute uses M/F), plus the derived map of
    sex-gated evidence code -> required sex."""

    cells: dict[tuple[str, str], dict[str, float]]
    sex_gates: dict[str, str]
```

Replace `tally_counts` with:

```python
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


def _sex_precondition(required_sex: str | None) -> Predicate | None:
    if required_sex is None:
        return None
    return Predicate(clauses=[(SEX_ATTR, {required_sex})])
```

Replace `_DDXPlusSeedSource` with a value-agnostic version:

```python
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
```

Replace `build_store` with:

```python
def build_store(cache_dir: Path | None = None) -> InMemoryStore:
    """Download (if needed), parse, tally, and seed an independent InMemoryStore from DDXPlus."""
    cache = cache_dir if cache_dir is not None else default_cache_dir()
    evidences = load_evidences(fetch_file(_EVIDENCES_FILE, cache))
    conditions = load_conditions(fetch_file(_CONDITIONS_FILE, cache))
    csv_path = fetch_file(_PATIENTS_FILE, cache)

    binary_codes = set(evidences)
    used_codes = {
        code for condition in conditions.values() for code in condition.applicable_codes & binary_codes
    }
    tallies = tally_counts(csv_path, conditions, binary_codes)

    objects = [Object(id=name, labels={"display": name}) for name in conditions]
    attributes = [
        Attribute(
            id=code,
            value_space=list(VALUE_SPACE),
            precondition=_sex_precondition(tallies.sex_gates.get(code)),
        )
        for code in used_codes
    ]
    attributes.append(Attribute(id=SEX_ATTR, value_space=list(SEX_VALUES)))
    store = InMemoryStore(objects=objects, attributes=attributes)

    learner = Learner(store=store, policy=LearningPolicy(), config=LearnerConfig())
    learner.seed(_DDXPlusSeedSource(tallies.cells))
    return store
```

Update the module docstring's tally sentence to mention SEX + gating (one line): `"...tallies per-condition binary yes/no counts plus SEX, derives sex-based gating, and seeds a fresh store via Learner.seed..."`.

- [ ] **Step 5: Run the SEX/tally tests, verify they pass**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -k "tally or sex or build_store_adds" -v`
Expected: all PASS.

- [ ] **Step 6: Keep the existing integration proof green under SEX**

The `test_build_store_drives_every_condition_into_its_own_top_3` test derives truth from `mean("yes") > mean("no")`, which is meaningless for the M/F SEX attribute. Replace its per-object answer logic so SEX is answered by the condition's majority sex. Replace the body of the `for obj in store.list_objects():` loop (lines 212-231) with:

```python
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
```

- [ ] **Step 7: Run the full file (integration may run if online)**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py -v`
Expected: unit tests PASS; the two integration tests PASS if network is available, else SKIP. If online, confirm the top-3 proof still holds with the enriched store.

- [ ] **Step 8: Gates + commit**

```bash
uv run ruff check kyh_triage tests && uv run ruff format --check . && uv run ty check
git add kyh_triage/ddxplus.py tests/kyh_triage/test_ddxplus.py
git commit -m "feat(kyh): add SEX as a scored attribute with data-derived demographic gating"
```

---

### Task A3: Ask SEX first in the CLI + gating proof

**Files:**
- Modify: `kyh_triage/cli.py`
- Test: `tests/kyh_triage/test_ddxplus.py`

**Interfaces:**
- Consumes: `build_store`, `SEX_ATTR`, the engine's `eligible_attributes`, `apply_answer`, `_ask`, `Question`.
- Produces: the `--ddxplus` CLI path asks SEX before the belief loop; a real-data test proving SEX=M makes the female-only evidences ineligible while SEX=F keeps them eligible.

- [ ] **Step 1: Write the failing gating-proof test**

Add to `tests/kyh_triage/test_ddxplus.py`:

```python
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

    # Female-only evidences, gated to SEX=F (True for F, False for M).
    gated_female = {
        a.id
        for a in store.list_attributes()
        if a.precondition is not None
        and a.precondition.evaluate({"SEX": "F"})
        and not a.precondition.evaluate({"SEX": "M"})
    }
    # Sanity: the known DDXPlus female-only codes are among the derived gates.
    assert {"E_167", "E_145", "E_163", "E_100"} <= gated_female

    male = engine.apply_answer(engine.start_session(SessionMode.GUESS), "SEX", "M")
    male_eligible = {a.id for a in engine.eligible_attributes(male)}
    assert not (gated_female & male_eligible), "female-only evidence eligible despite SEX=M"

    female = engine.apply_answer(engine.start_session(SessionMode.GUESS), "SEX", "F")
    female_eligible = {a.id for a in engine.eligible_attributes(female)}
    assert gated_female <= female_eligible, "female-only evidence should be eligible for SEX=F"
```

- [ ] **Step 2: Run it, verify it fails or skips**

Run: `uv run pytest tests/kyh_triage/test_ddxplus.py::test_ddxplus_gating_excludes_the_other_sex -v`
Expected: PASS if online (Task A2 already produces the gates) — but run it to confirm the store actually derives the four known gates on the *full* dataset. If it FAILS on the `<=` sanity assert, the full-data gate set differs from the 40k sample; widen the assert to `assert gated_female, "no sex gates derived"` and note which codes appeared. If offline: SKIP.

- [ ] **Step 3: Ask SEX first in the `--ddxplus` CLI path**

In `kyh_triage/cli.py`, in `main()`, immediately after `session = engine.start_session(SessionMode.GUESS)` (currently line 157) insert:

```python
    if args.ddxplus:
        sex_q = Question(id="SEX", prompt="What is your biological sex?", value_space=["M", "F"])
        sex_ans = _ask(sex_q, [("male", "M"), ("female", "F")])
        if sex_ans is None:
            print("\n (ended)")
            return 0
        session = engine.apply_answer(session, "SEX", sex_ans)
```

(`Question` and `_ask` are already imported/defined. SEX is added to `session.asked` by `apply_answer`, so `select_question` never re-asks it, and its answer gates the female-only evidences for the rest of the session.)

- [ ] **Step 4: Smoke-test the CLI path manually**

Run: `printf '2\n1\n1\n1\n1\nq\n' | uv run python -m kyh_triage.cli --ddxplus`
Expected: after the store builds, the first question is "What is your biological sex?" with `[1] male [2] female`; picking male then answering symptom questions never surfaces a pregnancy/menstruation question; exits cleanly.

- [ ] **Step 5: Confirm the curated demo path is unaffected**

Run: `uv run pytest tests/behavior/test_kyh_cli_smoke.py tests/kyh_triage/test_cli.py -v`
Expected: all PASS (the default/`--full` curated-schema paths do not ask SEX).

- [ ] **Step 6: Gates + commit**

```bash
uv run ruff check kyh_triage tests && uv run ruff format --check . && uv run ty check
git add kyh_triage/cli.py tests/kyh_triage/test_ddxplus.py
git commit -m "feat(kyh): ask SEX first in the --ddxplus CLI and prove demographic gating"
```

---

## Self-review notes

- **Spec coverage (Part A):** antecedents (A1), SEX scored attribute (A2), empirical sex-gating (A2 `_derive_sex_gates` + preconditions), SEX-first CLI (A3), enriched top-3 regression (A2 Step 6), gating proof (A3). Symptom hierarchy is an explicit non-goal — no task, by design.
- **`kym/` untouched:** only `kyh_triage/ddxplus.py`, `kyh_triage/cli.py`, and their tests change.
- **Parts B and C** (noisy-OR kernel, HPO) are deferred to their own plans — see the spec's build order.
