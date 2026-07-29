# KYH Vinmec Symptom KB Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the LLM-driven ingestion pipeline that turns `.data/Vinmec_crawl_md/` into a seeded `kym` store (disease `Object`s, symptom `Attribute`s, all flat/ungated), and wire it into `kyh_triage` as a fourth session mode.

**Architecture:** A small `kyh_triage/llm/` seam (`LLMProvider` protocol + `GeminiProvider`), and a five-stage `kyh_triage/vinmec/` pipeline (triage → extract → canonicalize → aggregate → build) that reads cached JSON between stages and writes into the `SqliteStore` from the companion plan (`2026-07-27-kym-sqlite-store.md`, **must be implemented first** — this plan imports `kym.storage.sqlite.SqliteStore` directly). `kyh_triage/context.py` and `cli.py` gain a `"vinmec"` mode alongside the existing `demo`/`ddxplus`/`noisy_or` modes. No `kym/engine`, `kym/kernel`, or `kym/model` changes anywhere in this plan.

**Tech Stack:** Python 3.12, `google-genai` SDK (new dependency), stdlib `sqlite3`/`json`/`hashlib`/`unicodedata`/`re`/`math` — no embedding/ML library beyond the Gemini embeddings API.

## Global Constraints

- **Prerequisite:** `docs/superpowers/plans/2026-07-27-kym-sqlite-store.md` must be complete (`kym.storage.sqlite.SqliteStore` importable and passing its own tests) before starting Task 8 of this plan.
- **No hierarchy.** Every symptom `Attribute` gets `precondition=None`. General and specific symptom mentions are both extracted but land as flat, independent attributes — see `docs/superpowers/specs/2026-07-24-kyh-vinmec-symptom-kb-design.md`'s "Why not a hierarchy" section. Do not add `Predicate` gating between symptoms in this plan.
- **The design premise (IG rewards discrimination, not breadth) is already locked in** by the existing `tests/kernel/test_naive_bayes.py::test_information_gain_prefers_discriminating_attribute` — no new kernel-level test is needed in this plan; that test already asserts a discriminating attribute outranks a non-discriminating one, and it must keep passing.
- **`kym/` stays frozen.** Every file this plan creates lives under `kyh_triage/`, `scripts/`, or `tests/` — nothing in `kym/` is modified.
- All ingestion writes go through `Learner.seed` → `update_cell`, never `bulk_put` (matches `ddxplus.py`).
- Every LLM-calling function takes its `LLMProvider` (and, where relevant, its embedding function) as an explicit parameter — never constructs one internally — so every pipeline stage is unit-testable with a fake, no network, no `GOOGLE_API_KEY` required for `pytest`.
- Lint (`ruff check kyh_triage scripts tests`) and `ty check kym` (kyh_triage isn't currently in the `ty` config's checked paths — don't add it unless a task below says to) must stay clean. Line length 100.
- New per-file lint exemptions needed: `"kyh_triage/vinmec/*.py"` and `"kyh_triage/llm/*.py"` do **not** need blanket exemptions — write code that passes `ruff`'s default `ALL` selection with the same narrow inline `# noqa` comments the existing codebase already uses (e.g. `# noqa: S101`, `# noqa: ARG002`, `# noqa: BLE001`) rather than adding new per-file-ignore blocks to `pyproject.toml`.

---

### Task 1: `LLMProvider` protocol + `google-genai` dependency

**Files:**
- Modify: `pyproject.toml` (`[project].dependencies`)
- Create: `kyh_triage/llm/__init__.py`, `kyh_triage/llm/provider.py`
- Test: `tests/kyh_triage/llm/test_provider.py`

**Interfaces:**
- Produces: `class LLMProvider(Protocol)` with `generate_json(self, prompt: str, schema: dict) -> dict`. Every later stage module (`triage.py`, `extract.py`, `ontology.py`) takes a `provider: LLMProvider` parameter typed against this.

- [ ] **Step 1: Add the dependency**

```toml
# pyproject.toml -- change this line:
dependencies = []
# to:
dependencies = ["google-genai>=1.0.0"]
```

Run: `uv sync`
Expected: `google-genai` (and its transitive deps) installed into `.venv`.

- [ ] **Step 2: Write the failing test**

```python
# tests/kyh_triage/llm/test_provider.py
from kyh_triage.llm.provider import LLMProvider


class _Fake:
    def generate_json(self, prompt: str, schema: dict) -> dict:
        return {"prompt": prompt, "schema": schema}


def test_fake_provider_satisfies_protocol() -> None:
    fake = _Fake()
    assert isinstance(fake, LLMProvider)
    assert fake.generate_json("hi", {"type": "object"}) == {
        "prompt": "hi",
        "schema": {"type": "object"},
    }


def test_plain_object_does_not_satisfy_protocol() -> None:
    assert not isinstance(object(), LLMProvider)
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/llm/test_provider.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_triage.llm'`

- [ ] **Step 4: Implement**

```python
# kyh_triage/llm/__init__.py
```
(empty file, marks the package)

```python
# kyh_triage/llm/provider.py
"""LLMProvider seam: every Vinmec pipeline stage depends on this shape only,
never a specific vendor SDK. See docs/superpowers/specs/
2026-07-24-kyh-vinmec-symptom-kb-design.md."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMProvider(Protocol):
    def generate_json(self, prompt: str, schema: dict) -> dict:
        """Send `prompt`, constrained to `schema` (a JSON Schema object), and
        return the parsed JSON response as a dict."""
        ...
```

- [ ] **Step 5: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/llm/test_provider.py -v`
Expected: PASS (2 tests)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock kyh_triage/llm/__init__.py kyh_triage/llm/provider.py tests/kyh_triage/llm/test_provider.py
git commit -m "feat(kyh_triage): add LLMProvider seam and google-genai dependency"
```

---

### Task 2: `GeminiProvider`

**Files:**
- Create: `kyh_triage/llm/gemini.py`
- Test: `tests/kyh_triage/llm/test_gemini.py`

**Interfaces:**
- Consumes: `kyh_triage.llm.provider.LLMProvider` (Task 1).
- Produces: `class GeminiProvider` satisfying `LLMProvider`, constructed as
  `GeminiProvider(model: str = "gemini-2.5-flash", client=None, max_attempts: int = 5, base_delay_seconds: float = 1.0, sleep: Callable[[float], None] = time.sleep)`. `client`, when omitted, is built from `genai.Client(api_key=os.environ["GOOGLE_API_KEY"]).models`; tests always inject a fake so no real SDK call or API key is needed.

- [ ] **Step 1: Write the failing test**

```python
# tests/kyh_triage/llm/test_gemini.py
from dataclasses import dataclass

import pytest

from kyh_triage.llm.gemini import GeminiProvider


@dataclass
class _FakeResponse:
    text: str


class _FlakyClient:
    """Fails `fail_times` calls with RuntimeError, then returns `final_text`."""

    def __init__(self, fail_times: int, final_text: str) -> None:
        self._fail_times = fail_times
        self._final_text = final_text
        self.calls = 0

    def generate_content(self, *, model: str, contents: str, config: object) -> _FakeResponse:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise RuntimeError("transient")
        return _FakeResponse(text=self._final_text)


def test_generate_json_parses_response_text() -> None:
    client = _FlakyClient(fail_times=0, final_text='{"answer": "yes"}')
    provider = GeminiProvider(client=client, sleep=lambda _seconds: None)

    assert provider.generate_json("prompt", {"type": "object"}) == {"answer": "yes"}


def test_generate_json_retries_on_transient_error_then_succeeds() -> None:
    client = _FlakyClient(fail_times=2, final_text='{"answer": "no"}')
    sleeps: list[float] = []
    provider = GeminiProvider(client=client, max_attempts=5, sleep=sleeps.append)

    result = provider.generate_json("prompt", {"type": "object"})

    assert result == {"answer": "no"}
    assert client.calls == 3
    assert sleeps == [1.0, 2.0]


def test_generate_json_raises_after_exhausting_retries() -> None:
    client = _FlakyClient(fail_times=10, final_text="unused")
    provider = GeminiProvider(client=client, max_attempts=3, sleep=lambda _seconds: None)

    with pytest.raises(RuntimeError, match="transient"):
        provider.generate_json("prompt", {"type": "object"})

    assert client.calls == 3
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/llm/test_gemini.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_triage.llm.gemini'`

- [ ] **Step 3: Implement**

```python
# kyh_triage/llm/gemini.py
"""Google Gemini implementation of LLMProvider. Reads GOOGLE_API_KEY from the
environment when no client is injected. `_client` is narrowed to the one
method GeminiProvider needs so tests can inject a fake without depending on
the real SDK's full client shape."""

import json
import os
import time
from collections.abc import Callable
from typing import Any, Protocol

from google import genai
from google.genai import types

_MAX_ATTEMPTS = 5
_BASE_DELAY_SECONDS = 1.0
_DEFAULT_MODEL = "gemini-2.5-flash"


class _ModelClient(Protocol):
    def generate_content(self, *, model: str, contents: str, config: Any) -> Any: ...


class GeminiProvider:
    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        client: _ModelClient | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        base_delay_seconds: float = _BASE_DELAY_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._client = (
            client if client is not None else genai.Client(api_key=os.environ["GOOGLE_API_KEY"]).models
        )
        self._max_attempts = max_attempts
        self._base_delay_seconds = base_delay_seconds
        self._sleep = sleep

    def generate_json(self, prompt: str, schema: dict) -> dict:
        config = types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=schema
        )
        last_error: Exception | None = None
        for attempt in range(self._max_attempts):
            try:
                response = self._client.generate_content(
                    model=self._model, contents=prompt, config=config
                )
                return json.loads(response.text)
            except Exception as exc:  # noqa: BLE001 -- retry on any transient SDK/network error
                last_error = exc
                if attempt + 1 < self._max_attempts:
                    self._sleep(self._base_delay_seconds * (2**attempt))
        assert last_error is not None  # noqa: S101 -- loop always sets it on every failing path
        raise last_error
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/llm/test_gemini.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Lint**

Run: `ruff check kyh_triage/llm`
Expected: no errors.

- [ ] **Step 6: Commit**

```bash
git add kyh_triage/llm/gemini.py tests/kyh_triage/llm/test_gemini.py
git commit -m "feat(kyh_triage): add GeminiProvider with retry/backoff"
```

---

### Task 3: `StageCache`

**Files:**
- Create: `kyh_triage/vinmec/__init__.py`, `kyh_triage/vinmec/cache.py`
- Test: `tests/kyh_triage/vinmec/test_cache.py`

**Interfaces:**
- Produces: `class StageCache` — `StageCache(directory: Path)`, `.get(source_path: Path) -> Any | None`, `.put(source_path: Path, value: Any) -> None`. Every later stage (`triage.py`, `extract.py`) takes one `StageCache` instance per stage.

- [ ] **Step 1: Write the failing test**

```python
# tests/kyh_triage/vinmec/test_cache.py
from pathlib import Path

from kyh_triage.vinmec.cache import StageCache


def test_get_returns_none_when_not_cached(tmp_path: Path) -> None:
    cache = StageCache(tmp_path / "stage1")
    assert cache.get(Path("article.md")) is None


def test_put_then_get_round_trips_value(tmp_path: Path) -> None:
    cache = StageCache(tmp_path / "stage1")
    source = Path("some/article.md")
    cache.put(source, {"label": "disease_article"})
    assert cache.get(source) == {"label": "disease_article"}


def test_key_is_stable_across_instances(tmp_path: Path) -> None:
    source = Path("some/article.md")
    StageCache(tmp_path / "stage1").put(source, {"n": 1})
    assert StageCache(tmp_path / "stage1").get(source) == {"n": 1}


def test_creates_directory_if_absent(tmp_path: Path) -> None:
    directory = tmp_path / "nested" / "stage1"
    StageCache(directory)
    assert directory.is_dir()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/vinmec/test_cache.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_triage.vinmec'`

- [ ] **Step 3: Implement**

```python
# kyh_triage/vinmec/__init__.py
```
(empty)

```python
# kyh_triage/vinmec/cache.py
"""Per-stage JSON cache for the Vinmec pipeline: each stage's output is
cached keyed by the source file's path, so a crash or rate-limit wall loses
no already-finished work -- rerunning a stage skips whatever's cached."""

import hashlib
import json
from pathlib import Path
from typing import Any


class StageCache:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._directory.mkdir(parents=True, exist_ok=True)

    def _path_for(self, source_path: Path) -> Path:
        key = hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()
        return self._directory / f"{key}.json"

    def get(self, source_path: Path) -> Any | None:
        cache_file = self._path_for(source_path)
        if not cache_file.exists():
            return None
        return json.loads(cache_file.read_text())

    def put(self, source_path: Path, value: Any) -> None:
        self._path_for(source_path).write_text(json.dumps(value))
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/vinmec/test_cache.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add kyh_triage/vinmec/__init__.py kyh_triage/vinmec/cache.py tests/kyh_triage/vinmec/test_cache.py
git commit -m "feat(kyh_triage): add per-stage JSON cache for the Vinmec pipeline"
```

---

### Task 4: Stage 1 — `triage.py`

**Files:**
- Create: `kyh_triage/vinmec/triage.py`
- Test: `tests/kyh_triage/vinmec/test_triage.py`

**Interfaces:**
- Consumes: `LLMProvider` (Task 1), `StageCache` (Task 3).
- Produces: `LABELS: tuple[str, ...]` (`"disease_article"`, `"drug_info"`, `"irrelevant"`), `classify_article(provider: LLMProvider, cache: StageCache, path: Path) -> str`.

- [ ] **Step 1: Write the failing test**

```python
# tests/kyh_triage/vinmec/test_triage.py
from pathlib import Path

from kyh_triage.vinmec.cache import StageCache
from kyh_triage.vinmec.triage import classify_article


class _FakeProvider:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.prompts: list[str] = []

    def generate_json(self, prompt: str, schema: dict) -> dict:
        self.prompts.append(prompt)
        return self.response


def test_classify_article_returns_llm_label(tmp_path: Path) -> None:
    article = tmp_path / "article.md"
    article.write_text("# Đau bụng dưới\nMột số nguyên nhân gây đau bụng dưới...")
    provider = _FakeProvider({"label": "disease_article"})
    cache = StageCache(tmp_path / "cache")

    label = classify_article(provider, cache, article)

    assert label == "disease_article"
    assert "Đau bụng dưới" in provider.prompts[0]


def test_classify_article_uses_cache_on_second_call(tmp_path: Path) -> None:
    article = tmp_path / "article.md"
    article.write_text("content")
    provider = _FakeProvider({"label": "drug_info"})
    cache = StageCache(tmp_path / "cache")

    classify_article(provider, cache, article)
    provider.response = {"label": "irrelevant"}  # would change the answer if re-queried

    label = classify_article(provider, cache, article)

    assert label == "drug_info"
    assert len(provider.prompts) == 1


def test_classify_article_falls_back_to_irrelevant_for_unexpected_label(tmp_path: Path) -> None:
    article = tmp_path / "article.md"
    article.write_text("content")
    provider = _FakeProvider({"label": "something_unexpected"})
    cache = StageCache(tmp_path / "cache")

    assert classify_article(provider, cache, article) == "irrelevant"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/vinmec/test_triage.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_triage.vinmec.triage'`

- [ ] **Step 3: Implement**

```python
# kyh_triage/vinmec/triage.py
"""Stage 1: classify each Vinmec article as disease_article / drug_info /
irrelevant using a cheap LLM pass over the title + a short excerpt. Only
disease_article proceeds to stage 2 (extract.py)."""

from pathlib import Path

from kyh_triage.llm.provider import LLMProvider
from kyh_triage.vinmec.cache import StageCache

LABELS: tuple[str, ...] = ("disease_article", "drug_info", "irrelevant")
_EXCERPT_CHARS = 500
_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(LABELS)}},
    "required": ["label"],
}


def _prompt(text: str) -> str:
    return (
        "Bạn là một bộ phân loại bài viết y tế. Đọc đoạn trích bài viết dưới đây và "
        "phân loại vào đúng MỘT nhãn: disease_article (nội dung giáo dục về bệnh/triệu "
        "chứng), drug_info (thông tin thuốc), hoặc irrelevant (tin tức, tuyển dụng, nội "
        "dung khác).\n\n---\n" + text
    )


def classify_article(provider: LLMProvider, cache: StageCache, path: Path) -> str:
    cached = cache.get(path)
    if cached is not None:
        return cached["label"]
    text = path.read_text(encoding="utf-8")[:_EXCERPT_CHARS]
    result = provider.generate_json(_prompt(text), _SCHEMA)
    label = result["label"] if result["label"] in LABELS else "irrelevant"
    cache.put(path, {"label": label})
    return label
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/vinmec/test_triage.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add kyh_triage/vinmec/triage.py tests/kyh_triage/vinmec/test_triage.py
git commit -m "feat(kyh_triage): add Vinmec pipeline stage 1 (article triage)"
```

---

### Task 5: Stage 2 — `extract.py`

**Files:**
- Create: `kyh_triage/vinmec/extract.py`
- Test: `tests/kyh_triage/vinmec/test_extract.py`

**Interfaces:**
- Consumes: `LLMProvider`, `StageCache`.
- Produces: `QUALIFIERS: tuple[str, ...]`, `@dataclass(frozen=True) SymptomMention(text: str, qualifier: str)`, `@dataclass(frozen=True) ArticleExtraction(diseases: list[str], symptoms: list[SymptomMention])`, `extract_article(provider: LLMProvider, cache: StageCache, path: Path) -> ArticleExtraction`. Task 7 (`aggregate.py`) and Task 9 (`run.py`) both consume `ArticleExtraction` by these exact field names.

- [ ] **Step 1: Write the failing test**

```python
# tests/kyh_triage/vinmec/test_extract.py
from pathlib import Path

from kyh_triage.vinmec.cache import StageCache
from kyh_triage.vinmec.extract import ArticleExtraction, SymptomMention, extract_article


class _FakeProvider:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.calls = 0

    def generate_json(self, prompt: str, schema: dict) -> dict:
        self.calls += 1
        return self.response


def test_extract_article_captures_general_and_specific_symptoms_separately(
    tmp_path: Path,
) -> None:
    article = tmp_path / "dau-bao-tu.md"
    article.write_text("Đau bao tử thường gây đau bụng, đặc biệt là đau bụng dưới.")
    provider = _FakeProvider(
        {
            "diseases": ["Viêm dạ dày"],
            "symptoms": [
                {"text": "đau bụng", "qualifier": "common"},
                {"text": "đau bụng dưới", "qualifier": "defining"},
            ],
        }
    )
    cache = StageCache(tmp_path / "cache")

    extraction = extract_article(provider, cache, article)

    assert extraction == ArticleExtraction(
        diseases=["Viêm dạ dày"],
        symptoms=[
            SymptomMention(text="đau bụng", qualifier="common"),
            SymptomMention(text="đau bụng dưới", qualifier="defining"),
        ],
    )


def test_extract_article_uses_cache_on_second_call(tmp_path: Path) -> None:
    article = tmp_path / "article.md"
    article.write_text("content")
    provider = _FakeProvider({"diseases": [], "symptoms": []})
    cache = StageCache(tmp_path / "cache")

    extract_article(provider, cache, article)
    extract_article(provider, cache, article)

    assert provider.calls == 1
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/vinmec/test_extract.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_triage.vinmec.extract'`

- [ ] **Step 3: Implement**

```python
# kyh_triage/vinmec/extract.py
"""Stage 2: for each disease_article, extract the disease(s) it discusses and
every symptom mention -- general or specific, whichever the text states --
each tagged with a qualifier. See docs/superpowers/specs/
2026-07-24-kyh-vinmec-symptom-kb-design.md: both granularities are captured
here; nothing downstream treats one as contingent on the other."""

from dataclasses import dataclass
from pathlib import Path

from kyh_triage.llm.provider import LLMProvider
from kyh_triage.vinmec.cache import StageCache

QUALIFIERS: tuple[str, ...] = ("defining", "common", "occasional", "rare")

_SCHEMA = {
    "type": "object",
    "properties": {
        "diseases": {"type": "array", "items": {"type": "string"}},
        "symptoms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "qualifier": {"type": "string", "enum": list(QUALIFIERS)},
                },
                "required": ["text", "qualifier"],
            },
        },
    },
    "required": ["diseases", "symptoms"],
}


@dataclass(frozen=True)
class SymptomMention:
    text: str
    qualifier: str


@dataclass(frozen=True)
class ArticleExtraction:
    diseases: list[str]
    symptoms: list[SymptomMention]


def _prompt(text: str) -> str:
    return (
        "Đọc bài viết y tế tiếng Việt sau. Liệt kê (1) (các) bệnh được thảo luận, và "
        "(2) MỌI triệu chứng được đề cập -- bao gồm cả triệu chứng chung chung (vd: "
        "'đau bụng') VÀ triệu chứng cụ thể (vd: 'đau bụng dưới') nếu bài viết nêu cả hai "
        "-- mỗi triệu chứng kèm mức độ: defining (đặc trưng), common (thường gặp), "
        "occasional (thỉnh thoảng), hoặc rare (hiếm gặp).\n\n---\n" + text
    )


def extract_article(provider: LLMProvider, cache: StageCache, path: Path) -> ArticleExtraction:
    cached = cache.get(path)
    if cached is None:
        text = path.read_text(encoding="utf-8")
        cached = provider.generate_json(_prompt(text), _SCHEMA)
        cache.put(path, cached)
    return ArticleExtraction(
        diseases=list(cached["diseases"]),
        symptoms=[
            SymptomMention(text=s["text"], qualifier=s["qualifier"]) for s in cached["symptoms"]
        ],
    )
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/vinmec/test_extract.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add kyh_triage/vinmec/extract.py tests/kyh_triage/vinmec/test_extract.py
git commit -m "feat(kyh_triage): add Vinmec pipeline stage 2 (article extraction)"
```

---

### Task 6: Stage 3 — `ontology.py`

**Files:**
- Create: `kyh_triage/vinmec/ontology.py`
- Test: `tests/kyh_triage/vinmec/test_ontology.py`

**Interfaces:**
- Consumes: `LLMProvider`.
- Produces:
  - `EmbedFn = Callable[[list[str]], list[list[float]]]`
  - `@dataclass(frozen=True) CanonicalEntity(id: str, vi_label: str, aliases: tuple[str, ...])` — generic over diseases and symptoms alike (both are just "canonical vocabulary entries"; `run.py` in Task 9 calls `canonicalize()` once for each).
  - `canonicalize(mentions: list[str], embed: EmbedFn, provider: LLMProvider) -> list[CanonicalEntity]`
  - `build_alias_index(entities: list[CanonicalEntity]) -> dict[str, str]` (raw mention → canonical id)
  - `save_ontology(path: Path, diseases: list[CanonicalEntity], symptoms: list[CanonicalEntity]) -> None`
  - `load_ontology(path: Path) -> tuple[list[CanonicalEntity], list[CanonicalEntity]]` (returns `(diseases, symptoms)`)

- [ ] **Step 1: Write the failing test**

```python
# tests/kyh_triage/vinmec/test_ontology.py
import json
from pathlib import Path

from kyh_triage.vinmec.ontology import (
    CanonicalEntity,
    build_alias_index,
    canonicalize,
    load_ontology,
    save_ontology,
)


class _FakeProvider:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate_json(self, prompt: str, schema: dict) -> dict:
        self.prompts.append(prompt)
        return self._responses.pop(0)


def _fake_embed(vectors: dict[str, list[float]]):
    def embed(mentions: list[str]) -> list[list[float]]:
        return [vectors[m] for m in mentions]

    return embed


def test_canonicalize_merges_true_synonyms_into_one_id() -> None:
    vectors = {"đau dạ dày": [1.0, 0.0], "đau bao tử": [0.99, 0.01]}
    provider = _FakeProvider(
        [{"distinct_groups": [{"label": "Đau dạ dày", "members": ["đau dạ dày", "đau bao tử"]}]}]
    )

    canonical = canonicalize(list(vectors), _fake_embed(vectors), provider)

    assert canonical == [
        CanonicalEntity(
            id="dau_da_day", vi_label="Đau dạ dày", aliases=("đau dạ dày", "đau bao tử")
        )
    ]


def test_canonicalize_keeps_general_and_specific_symptoms_distinct() -> None:
    vectors = {"đau bụng": [1.0, 0.0], "đau bụng dưới": [0.0, 1.0]}
    provider = _FakeProvider(
        [
            {"distinct_groups": [{"label": "Đau bụng", "members": ["đau bụng"]}]},
            {"distinct_groups": [{"label": "Đau bụng dưới", "members": ["đau bụng dưới"]}]},
        ]
    )

    canonical = canonicalize(list(vectors), _fake_embed(vectors), provider)

    assert {c.id for c in canonical} == {"dau_bung", "dau_bung_duoi"}


def test_canonicalize_splits_a_cluster_the_llm_flags_as_mixed() -> None:
    # Embeddings put both mentions in one cluster (cosine >= threshold), but
    # the LLM response splits them back into two distinct_groups -- the LLM
    # pass is the correction step for over-eager clustering.
    vectors = {"đau bụng": [1.0, 0.0], "đau bụng dưới": [0.9, 0.1]}
    provider = _FakeProvider(
        [
            {
                "distinct_groups": [
                    {"label": "Đau bụng", "members": ["đau bụng"]},
                    {"label": "Đau bụng dưới", "members": ["đau bụng dưới"]},
                ]
            }
        ]
    )

    canonical = canonicalize(list(vectors), _fake_embed(vectors), provider)

    assert len(canonical) == 2
    assert len(provider.prompts) == 1  # one LLM call for the one (over-merged) cluster


def test_build_alias_index_maps_label_and_aliases_to_id() -> None:
    canonical = [CanonicalEntity(id="dau_bung", vi_label="Đau bụng", aliases=("đau bụng",))]
    assert build_alias_index(canonical) == {"Đau bụng": "dau_bung", "đau bụng": "dau_bung"}


def test_save_and_load_ontology_round_trip(tmp_path: Path) -> None:
    diseases = [CanonicalEntity(id="gastritis", vi_label="Viêm dạ dày", aliases=("Đau bao tử",))]
    symptoms = [CanonicalEntity(id="abdominal_pain", vi_label="Đau bụng", aliases=())]
    path = tmp_path / "ontology.json"

    save_ontology(path, diseases, symptoms)
    loaded_diseases, loaded_symptoms = load_ontology(path)

    assert loaded_diseases == diseases
    assert loaded_symptoms == symptoms
    assert json.loads(path.read_text())["diseases"][0]["vi_label"] == "Viêm dạ dày"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/vinmec/test_ontology.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_triage.vinmec.ontology'`

- [ ] **Step 3: Implement**

```python
# kyh_triage/vinmec/ontology.py
"""Stage 3: merge raw mentions across all articles into a flat canonical
vocabulary (diseases and symptoms alike). Clustering only ever merges true
synonyms/near-duplicate phrasings of the SAME real-world entity -- a general
and a specific symptom (e.g. "đau bụng" vs "đau bụng dưới") must stay
distinct, never merged into each other. See docs/superpowers/specs/
2026-07-24-kyh-vinmec-symptom-kb-design.md."""

import json
import math
import re
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from kyh_triage.llm.provider import LLMProvider

EmbedFn = Callable[[list[str]], list[list[float]]]

_SIMILARITY_THRESHOLD = 0.85
_VIETNAMESE_D_MAP = str.maketrans({"Đ": "D", "đ": "d"})
_CANONICALIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "distinct_groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "members": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["label", "members"],
            },
        }
    },
    "required": ["distinct_groups"],
}


@dataclass(frozen=True)
class CanonicalEntity:
    id: str
    vi_label: str
    aliases: tuple[str, ...]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _cluster(mentions: list[str], embeddings: list[list[float]]) -> list[list[str]]:
    """Greedy single-linkage clustering by cosine similarity, deterministic
    over input order (mentions are pre-sorted by the caller)."""
    clusters: list[list[int]] = []
    for i in range(len(mentions)):
        placed = False
        for cluster in clusters:
            if any(
                _cosine_similarity(embeddings[i], embeddings[j]) >= _SIMILARITY_THRESHOLD
                for j in cluster
            ):
                cluster.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
    return [[mentions[i] for i in cluster] for cluster in clusters]


def _slugify(label: str) -> str:
    ascii_label = label.translate(_VIETNAMESE_D_MAP)
    normalized = unicodedata.normalize("NFKD", ascii_label)
    stripped = "".join(c for c in normalized if not unicodedata.combining(c))
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", stripped).strip("_").lower()
    return slug or "entity"


def _canonicalize_prompt(cluster: list[str]) -> str:
    joined = "\n".join(f"- {mention}" for mention in cluster)
    return (
        "Các cụm từ sau được nhóm vì có thể là cách diễn đạt khác nhau của CÙNG một "
        "khái niệm y tế. Với mỗi nhóm THỰC SỰ khác biệt (vd: một khái niệm chung chung "
        "khác với một khái niệm cụ thể hơn -- 'đau bụng' KHÔNG giống 'đau bụng dưới'), "
        "hãy tách riêng và đặt một nhãn tiếng Việt chuẩn cho từng nhóm.\n\n" + joined
    )


def canonicalize(
    mentions: list[str],
    embed: EmbedFn,
    provider: LLMProvider,
) -> list[CanonicalEntity]:
    unique_mentions = sorted(set(mentions))
    if not unique_mentions:
        return []
    embeddings = embed(unique_mentions)
    clusters = _cluster(unique_mentions, embeddings)

    canonical: list[CanonicalEntity] = []
    seen_ids: set[str] = set()
    for cluster in clusters:
        response = provider.generate_json(_canonicalize_prompt(cluster), _CANONICALIZE_SCHEMA)
        for group in response["distinct_groups"]:
            base_id = _slugify(group["label"])
            unique_id, suffix = base_id, 2
            while unique_id in seen_ids:
                unique_id = f"{base_id}_{suffix}"
                suffix += 1
            seen_ids.add(unique_id)
            canonical.append(
                CanonicalEntity(
                    id=unique_id, vi_label=group["label"], aliases=tuple(group["members"])
                )
            )
    return canonical


def build_alias_index(entities: list[CanonicalEntity]) -> dict[str, str]:
    index: dict[str, str] = {}
    for entity in entities:
        index[entity.vi_label] = entity.id
        for alias in entity.aliases:
            index[alias] = entity.id
    return index


def save_ontology(
    path: Path, diseases: list[CanonicalEntity], symptoms: list[CanonicalEntity]
) -> None:
    payload = {
        "diseases": [asdict(d) | {"aliases": list(d.aliases)} for d in diseases],
        "symptoms": [asdict(s) | {"aliases": list(s.aliases)} for s in symptoms],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))


def load_ontology(path: Path) -> tuple[list[CanonicalEntity], list[CanonicalEntity]]:
    payload = json.loads(path.read_text())
    diseases = [
        CanonicalEntity(id=d["id"], vi_label=d["vi_label"], aliases=tuple(d["aliases"]))
        for d in payload["diseases"]
    ]
    symptoms = [
        CanonicalEntity(id=s["id"], vi_label=s["vi_label"], aliases=tuple(s["aliases"]))
        for s in payload["symptoms"]
    ]
    return diseases, symptoms
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/vinmec/test_ontology.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Lint**

Run: `ruff check kyh_triage/vinmec/ontology.py`
Expected: no errors. (`asdict(d) | {...}` producing a `dict[str, Any]` is intentional — `d.aliases` is a tuple and must become a JSON-safe list before `json.dumps`.)

- [ ] **Step 6: Commit**

```bash
git add kyh_triage/vinmec/ontology.py tests/kyh_triage/vinmec/test_ontology.py
git commit -m "feat(kyh_triage): add Vinmec pipeline stage 3 (flat canonicalization)"
```

---

### Task 7: Stage 4 — `aggregate.py`

**Files:**
- Create: `kyh_triage/vinmec/aggregate.py`
- Test: `tests/kyh_triage/vinmec/test_aggregate.py`

**Interfaces:**
- Consumes: `kyh_triage.vinmec.extract.ArticleExtraction` (Task 5), `kym.storage.seed.SeedRecord`.
- Produces: `QUALIFIER_COUNTS: dict[str, dict[str, float]]`,
  `seed_records_for_article(extraction: ArticleExtraction, disease_index: dict[str, str], symptom_index: dict[str, str], article_id: str) -> list[SeedRecord]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/kyh_triage/vinmec/test_aggregate.py
from kyh_triage.vinmec.aggregate import seed_records_for_article
from kyh_triage.vinmec.extract import ArticleExtraction, SymptomMention


def test_seed_records_for_article_joins_diseases_with_symptoms() -> None:
    extraction = ArticleExtraction(
        diseases=["Viêm dạ dày"],
        symptoms=[
            SymptomMention(text="đau bụng", qualifier="common"),
            SymptomMention(text="sốt", qualifier="rare"),
        ],
    )
    disease_index = {"Viêm dạ dày": "gastritis"}
    symptom_index = {"đau bụng": "abdominal_pain", "sốt": "fever"}

    records = seed_records_for_article(extraction, disease_index, symptom_index, "article-1")

    by_key = {(r.object_id, r.attribute_id, r.value): r.weight for r in records}
    assert by_key[("gastritis", "abdominal_pain", "yes")] == 35.0
    assert by_key[("gastritis", "abdominal_pain", "no")] == 15.0
    assert by_key[("gastritis", "fever", "yes")] == 10.0
    assert by_key[("gastritis", "fever", "no")] == 40.0
    assert len(records) == 4


def test_seed_records_skips_uncanonicalized_disease_mentions() -> None:
    extraction = ArticleExtraction(
        diseases=["Unknown disease"],
        symptoms=[SymptomMention(text="đau bụng", qualifier="common")],
    )
    records = seed_records_for_article(
        extraction,
        disease_index={},
        symptom_index={"đau bụng": "abdominal_pain"},
        article_id="a",
    )
    assert records == []


def test_obs_id_is_unique_per_article_disease_symptom_value() -> None:
    extraction = ArticleExtraction(
        diseases=["Viêm dạ dày"], symptoms=[SymptomMention(text="đau bụng", qualifier="common")]
    )
    records = seed_records_for_article(
        extraction, {"Viêm dạ dày": "gastritis"}, {"đau bụng": "abdominal_pain"}, "article-1"
    )
    assert {r.obs_id for r in records} == {
        "vinmec:gastritis:abdominal_pain:article-1:yes",
        "vinmec:gastritis:abdominal_pain:article-1:no",
    }
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/vinmec/test_aggregate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_triage.vinmec.aggregate'`

- [ ] **Step 3: Implement**

```python
# kyh_triage/vinmec/aggregate.py
"""Stage 4: convert extracted (disease, symptom, qualifier) evidence into
kym SeedRecords via a fixed qualifier -> Dirichlet pseudo-count table (same
convention kyh_triage/schema.py already uses for its Y/N/W truth table).
Every disease an article names is credited with every symptom that same
article mentions -- multiple articles about the same (disease, symptom)
pair accumulate additively once Learner.seed applies these records, so no
extra aggregation logic is needed here beyond this per-article join."""

from kym.storage.seed import SeedRecord
from kyh_triage.vinmec.extract import ArticleExtraction

QUALIFIER_COUNTS: dict[str, dict[str, float]] = {
    "defining": {"yes": 45.0, "no": 5.0},
    "common": {"yes": 35.0, "no": 15.0},
    "occasional": {"yes": 25.0, "no": 25.0},
    "rare": {"yes": 10.0, "no": 40.0},
}


def seed_records_for_article(
    extraction: ArticleExtraction,
    disease_index: dict[str, str],
    symptom_index: dict[str, str],
    article_id: str,
) -> list[SeedRecord]:
    records: list[SeedRecord] = []
    disease_ids = {disease_index[name] for name in extraction.diseases if name in disease_index}
    for disease_id in disease_ids:
        for mention in extraction.symptoms:
            symptom_id = symptom_index.get(mention.text)
            if symptom_id is None:
                continue
            for value, weight in QUALIFIER_COUNTS[mention.qualifier].items():
                records.append(
                    SeedRecord(
                        object_id=disease_id,
                        attribute_id=symptom_id,
                        value=value,
                        weight=weight,
                        obs_id=f"vinmec:{disease_id}:{symptom_id}:{article_id}:{value}",
                    )
                )
    return records
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/vinmec/test_aggregate.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add kyh_triage/vinmec/aggregate.py tests/kyh_triage/vinmec/test_aggregate.py
git commit -m "feat(kyh_triage): add Vinmec pipeline stage 4 (evidence aggregation)"
```

---

### Task 8: Stage 5 — `build.py`

**Files:**
- Create: `kyh_triage/vinmec/build.py`
- Test: `tests/kyh_triage/vinmec/test_build.py`

**Prerequisite:** `kym.storage.sqlite.SqliteStore` must exist (`2026-07-27-kym-sqlite-store.md`, Task 1).

**Interfaces:**
- Consumes: `kym.storage.sqlite.SqliteStore`, `kym.storage.seed.{SeedRecord, SeedSource}`, `kym.learning.learner.Learner`, `kym.learning.policy.LearningPolicy`, `kym.config.LearnerConfig`, `kyh_triage.vinmec.ontology.CanonicalEntity`.
- Produces: `VALUE_SPACE: list[str]` (`["yes", "no"]`), `default_cache_dir() -> Path`, `build_store(path: Path, diseases: list[CanonicalEntity], symptoms: list[CanonicalEntity], records: list[SeedRecord]) -> SqliteStore`. Task 9 (`run.py`) and Task 10 (`context.py`) both call `default_cache_dir()` and `build_store`.

- [ ] **Step 1: Write the failing test**

```python
# tests/kyh_triage/vinmec/test_build.py
from pathlib import Path

from kym.storage.seed import SeedRecord
from kyh_triage.vinmec.build import build_store
from kyh_triage.vinmec.ontology import CanonicalEntity


def test_build_store_seeds_objects_attributes_and_cells(tmp_path: Path) -> None:
    diseases = [CanonicalEntity(id="gastritis", vi_label="Viêm dạ dày", aliases=("Đau dạ dày",))]
    symptoms = [CanonicalEntity(id="abdominal_pain", vi_label="Đau bụng", aliases=())]
    records = [
        SeedRecord(
            object_id="gastritis",
            attribute_id="abdominal_pain",
            value="yes",
            weight=35.0,
            obs_id="vinmec:gastritis:abdominal_pain:a1:yes",
        ),
        SeedRecord(
            object_id="gastritis",
            attribute_id="abdominal_pain",
            value="no",
            weight=15.0,
            obs_id="vinmec:gastritis:abdominal_pain:a1:no",
        ),
    ]

    store = build_store(tmp_path / "nested" / "vinmec.db", diseases, symptoms, records)

    assert store.get_object("gastritis").labels == {"display": "Viêm dạ dày"}
    assert store.get_attribute("abdominal_pain").precondition is None
    assert store.get_cell("gastritis", "abdominal_pain").counts == {"yes": 35.0, "no": 15.0}


def test_build_store_is_idempotent_via_obs_id_dedup(tmp_path: Path) -> None:
    diseases = [CanonicalEntity(id="gastritis", vi_label="Viêm dạ dày", aliases=())]
    symptoms = [CanonicalEntity(id="abdominal_pain", vi_label="Đau bụng", aliases=())]
    records = [
        SeedRecord(
            object_id="gastritis",
            attribute_id="abdominal_pain",
            value="yes",
            weight=35.0,
            obs_id="vinmec:gastritis:abdominal_pain:a1:yes",
        )
    ]
    path = tmp_path / "vinmec.db"

    build_store(path, diseases, symptoms, records)
    store_again = build_store(path, diseases, symptoms, records)

    assert store_again.get_cell("gastritis", "abdominal_pain").counts == {"yes": 35.0}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/vinmec/test_build.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_triage.vinmec.build'`

- [ ] **Step 3: Implement**

```python
# kyh_triage/vinmec/build.py
"""Stage 5: build a persistent SqliteStore from every article's aggregated
evidence and the canonical ontology -- one Object per canonical disease, one
Attribute per canonical symptom, all with precondition=None (see the design
doc's "why not a hierarchy")."""

import os
from collections.abc import Iterable
from pathlib import Path

from kym.config import LearnerConfig
from kym.learning.learner import Learner
from kym.learning.policy import LearningPolicy
from kym.model.attribute import Attribute
from kym.model.object import Object
from kym.storage.seed import SeedRecord, SeedSource
from kym.storage.sqlite import SqliteStore
from kyh_triage.vinmec.ontology import CanonicalEntity

_SOURCE = "SEED:vinmec"
VALUE_SPACE: list[str] = ["yes", "no"]


def default_cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return base / "kyh_triage" / "vinmec"


class _VinmecSeedSource(SeedSource):
    def __init__(self, records: Iterable[SeedRecord]) -> None:
        self._records = list(records)

    @property
    def source_tag(self) -> str:
        return _SOURCE

    def iter_records(self) -> Iterable[SeedRecord]:
        return iter(self._records)


def build_store(
    path: Path,
    diseases: list[CanonicalEntity],
    symptoms: list[CanonicalEntity],
    records: list[SeedRecord],
) -> SqliteStore:
    path.parent.mkdir(parents=True, exist_ok=True)
    objects = [Object(id=d.id, labels={"display": d.vi_label}) for d in diseases]
    attributes = [Attribute(id=s.id, value_space=list(VALUE_SPACE)) for s in symptoms]
    store = SqliteStore(path, objects=objects, attributes=attributes)
    learner = Learner(store=store, policy=LearningPolicy(), config=LearnerConfig())
    learner.seed(_VinmecSeedSource(records))
    return store
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/vinmec/test_build.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add kyh_triage/vinmec/build.py tests/kyh_triage/vinmec/test_build.py
git commit -m "feat(kyh_triage): add Vinmec pipeline stage 5 (store construction)"
```

---

### Task 9: Orchestration — `run.py` + `scripts/vinmec_ingest.py`

**Files:**
- Create: `kyh_triage/vinmec/run.py`, `scripts/vinmec_ingest.py`
- Test: `tests/kyh_triage/vinmec/test_run.py`

**Interfaces:**
- Consumes: every stage from Tasks 4–8 (`triage.classify_article`, `extract.extract_article`, `ontology.canonicalize`/`build_alias_index`/`save_ontology`, `aggregate.seed_records_for_article`, `build.build_store`).
- Produces: `run_pipeline(articles_dir: Path, cache_dir: Path, provider: LLMProvider, embed: EmbedFn) -> Path` (returns the built store's path). `scripts/vinmec_ingest.py` is the real, network-calling driver — not unit tested (see Step 6).

- [ ] **Step 1: Write the failing test**

```python
# tests/kyh_triage/vinmec/test_run.py
from pathlib import Path

from kym.storage.sqlite import SqliteStore
from kyh_triage.vinmec.run import run_pipeline


class _FakeProvider:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)

    def generate_json(self, prompt: str, schema: dict) -> dict:
        return self._responses.pop(0)


def _fake_embed(mentions: list[str]) -> list[list[float]]:
    return [[1.0] for _ in mentions]


def test_run_pipeline_builds_a_seeded_store_from_two_articles(tmp_path: Path) -> None:
    articles_dir = tmp_path / "articles"
    articles_dir.mkdir()
    (articles_dir / "a-disease.md").write_text("Đau dạ dày thường gây đau bụng.")
    (articles_dir / "b-drug.md").write_text("Thông tin về thuốc panadol.")

    provider = _FakeProvider(
        [
            {"label": "disease_article"},  # triage: a-disease.md
            {"label": "drug_info"},  # triage: b-drug.md (skipped after this)
            {  # extract: a-disease.md
                "diseases": ["Đau dạ dày"],
                "symptoms": [{"text": "đau bụng", "qualifier": "common"}],
            },
            {"distinct_groups": [{"label": "Đau dạ dày", "members": ["Đau dạ dày"]}]},  # diseases
            {"distinct_groups": [{"label": "Đau bụng", "members": ["đau bụng"]}]},  # symptoms
        ]
    )
    cache_dir = tmp_path / "cache"

    store_path = run_pipeline(articles_dir, cache_dir, provider, _fake_embed)

    store = SqliteStore(store_path)
    assert {o.id for o in store.list_objects()} == {"dau_da_day"}
    assert {a.id for a in store.list_attributes()} == {"dau_bung"}
    assert store.get_cell("dau_da_day", "dau_bung").counts == {"yes": 35.0, "no": 15.0}
    assert (cache_dir / "ontology.json").exists()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/vinmec/test_run.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'kyh_triage.vinmec.run'`

- [ ] **Step 3: Implement `run.py`**

```python
# kyh_triage/vinmec/run.py
"""Orchestrates all five pipeline stages end-to-end over a directory of
articles. Provider/embed are injected so this is testable without network;
scripts/vinmec_ingest.py wires up the real GeminiProvider + Gemini
embeddings for the actual 80k-file corpus."""

from pathlib import Path

from kyh_triage.llm.provider import LLMProvider
from kyh_triage.vinmec import aggregate, build, extract, ontology, triage
from kyh_triage.vinmec.cache import StageCache
from kyh_triage.vinmec.ontology import EmbedFn


def run_pipeline(
    articles_dir: Path,
    cache_dir: Path,
    provider: LLMProvider,
    embed: EmbedFn,
) -> Path:
    triage_cache = StageCache(cache_dir / "triage")
    extract_cache = StageCache(cache_dir / "extract")

    extractions: dict[str, extract.ArticleExtraction] = {}
    for path in sorted(articles_dir.glob("*.md")):
        if triage.classify_article(provider, triage_cache, path) != "disease_article":
            continue
        extractions[path.stem] = extract.extract_article(provider, extract_cache, path)

    disease_mentions = sorted({name for e in extractions.values() for name in e.diseases})
    symptom_mentions = sorted({m.text for e in extractions.values() for m in e.symptoms})
    diseases = ontology.canonicalize(disease_mentions, embed, provider)
    symptoms = ontology.canonicalize(symptom_mentions, embed, provider)
    disease_index = ontology.build_alias_index(diseases)
    symptom_index = ontology.build_alias_index(symptoms)

    records = [
        record
        for article_id, extraction in extractions.items()
        for record in aggregate.seed_records_for_article(
            extraction, disease_index, symptom_index, article_id
        )
    ]

    store_path = cache_dir / "store.db"
    build.build_store(store_path, diseases, symptoms, records)
    ontology.save_ontology(cache_dir / "ontology.json", diseases, symptoms)
    return store_path
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/vinmec/test_run.py -v`
Expected: PASS (1 test)

- [ ] **Step 5: Write `scripts/vinmec_ingest.py`** (the real driver — no test in this step; see note below)

```python
# scripts/vinmec_ingest.py
"""Run the full Vinmec ingestion pipeline against the real corpus using the
real Gemini provider and embeddings API. Long-running (80k articles) and
requires GOOGLE_API_KEY -- not part of the pytest/CI surface (see
tests/kyh_triage/vinmec/test_run.py for the fake-provider version of this
same composition). Run: uv run python scripts/vinmec_ingest.py [articles_dir]
"""

import sys
from pathlib import Path

from google import genai

from kyh_triage.llm.gemini import GeminiProvider
from kyh_triage.vinmec.build import default_cache_dir
from kyh_triage.vinmec.run import run_pipeline

_EMBEDDING_MODEL = "text-embedding-004"
_DEFAULT_ARTICLES_DIR = Path(".data/Vinmec_crawl_md")


def _embed(client: genai.Client, mentions: list[str]) -> list[list[float]]:
    response = client.models.embed_content(model=_EMBEDDING_MODEL, contents=mentions)
    return [embedding.values for embedding in response.embeddings]


def main() -> int:
    articles_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else _DEFAULT_ARTICLES_DIR
    client = genai.Client()
    provider = GeminiProvider()

    store_path = run_pipeline(
        articles_dir, default_cache_dir(), provider, lambda mentions: _embed(client, mentions)
    )
    print(f"Store written to {store_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 6: Lint**

No `pyproject.toml` edit is needed — the existing `"scripts/**/*.py" = ["T201", "INP001"]` per-file-ignore already covers `scripts/vinmec_ingest.py`'s `print()` call and lack of `__init__.py`.

Run: `ruff check scripts/vinmec_ingest.py kyh_triage/vinmec tests/kyh_triage/vinmec`
Expected: no errors.

**Why `scripts/vinmec_ingest.py` has no automated test:** it requires a live `GOOGLE_API_KEY`, network access, and the full 80k-file corpus — none of which belong in `pytest`/CI. `run_pipeline`'s own test (Step 1–4) already proves the composition is correct with fakes; this script only wires real implementations into that already-tested function. Verify it manually per the design doc's testing plan: run it against a small manually-copied subset of `.data/Vinmec_crawl_md/` first (a handful of files in a scratch directory), inspect the resulting `ontology.json` and `store.db` by hand, before pointing it at the full corpus.

- [ ] **Step 7: Commit**

```bash
git add kyh_triage/vinmec/run.py scripts/vinmec_ingest.py tests/kyh_triage/vinmec/test_run.py
git commit -m "feat(kyh_triage): add Vinmec pipeline orchestration and ingest script"
```

---

### Task 10: Engine integration — `context.py` `"vinmec"` mode + `cli.py --vinmec`

**Files:**
- Modify: `kyh_triage/context.py`, `kyh_triage/cli.py`
- Test: `tests/kyh_triage/test_context.py` (extend), `tests/kyh_triage/test_cli.py` (no change needed — existing tests only check `_TRIAGE_SCALE`/`_RED_FLAG_SCALE`, unaffected)

**Interfaces:**
- Consumes: `kyh_triage.vinmec.build.{default_cache_dir, build_store}`, `kyh_triage.vinmec.ontology.load_ontology`.
- Produces: `context.Mode` gains `"vinmec"`; `context.build_context("vinmec")` returns a `SessionContext` reading the persisted store at `build.default_cache_dir()`.

- [ ] **Step 1: Write the failing test**

```python
# tests/kyh_triage/test_context.py -- add this test to the existing file
from pathlib import Path

import pytest

from kyh_triage.vinmec import build as vinmec_build
from kyh_triage.vinmec import ontology as vinmec_ontology
from kyh_triage.vinmec.ontology import CanonicalEntity


def test_build_context_vinmec_uses_naive_bayes_over_the_persisted_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "vinmec"
    monkeypatch.setattr(vinmec_build, "default_cache_dir", lambda: cache_dir)

    diseases = [CanonicalEntity(id="gastritis", vi_label="Viêm dạ dày", aliases=())]
    symptoms = [CanonicalEntity(id="abdominal_pain", vi_label="Đau bụng", aliases=())]
    vinmec_build.build_store(cache_dir / "store.db", diseases, symptoms, records=[])
    vinmec_ontology.save_ontology(cache_dir / "ontology.json", diseases, symptoms)

    ctx = context.build_context("vinmec")

    assert ctx.names == {"gastritis": "Viêm dạ dày"}
    assert ctx.prompts == {"abdominal_pain": "Bạn có bị đau bụng không?"}
    session = ctx.engine.start_session(SessionMode.GUESS)
    assert ctx.engine.result(session).is_normalized is True
```

(This test goes in the existing `tests/kyh_triage/test_context.py`, which already has `from kyh_triage import context, schema` and `from kym.model.enums import SessionMode` at the top — add the two new imports above alongside them.)

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/kyh_triage/test_context.py::test_build_context_vinmec_uses_naive_bayes_over_the_persisted_store -v`
Expected: FAIL — `KeyError`/`ValueError` from `build_context` not recognizing `"vinmec"` as a valid mode (falls through to the `ddxplus`-shaped branch and tries to download DDXPlus, or raises `TypeError`/`AttributeError` on the `Literal` — either way, not the assertions below).

- [ ] **Step 3: Modify `kyh_triage/context.py`**

Change the `Mode` literal (currently `context.py:20`):

```python
# before
Mode = Literal["demo", "ddxplus", "noisy_or"]

# after
Mode = Literal["demo", "ddxplus", "noisy_or", "vinmec"]
```

Add the import (alongside the existing `from kyh_triage import ddxplus, schema, triage` on line 9):

```python
# before
from kyh_triage import ddxplus, schema, triage

# after
from kyh_triage import ddxplus, schema, triage
from kyh_triage.vinmec import build as vinmec_build
from kyh_triage.vinmec import ontology as vinmec_ontology
```

Add the `"vinmec"` branch at the top of `build_context`, right after the existing `"demo"` branch returns (i.e., insert before the line `store = ddxplus.build_store()` that currently starts the DDXPlus path):

```python
    if mode == "vinmec":
        cache_dir = vinmec_build.default_cache_dir()
        store = SqliteStore(cache_dir / "store.db")
        _diseases, symptoms = vinmec_ontology.load_ontology(cache_dir / "ontology.json")
        kernel: InferenceKernel = NaiveBayesKernel(
            store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig()
        )
        engine = InferenceEngine(
            store=store,
            kernel=kernel,
            gating=PreconditionGating(),
            config=EngineConfig(max_questions=None),
        )
        return SessionContext(
            store=store,
            kernel=kernel,
            engine=engine,
            names={o.id: o.labels.get("display", o.id) for o in store.list_objects()},
            prompts={s.id: f"Bạn có bị {s.vi_label.lower()} không?" for s in symptoms},
        )

    store = ddxplus.build_store()
```

Add the `SqliteStore` import alongside the existing `from kym.storage.base import KnowledgeStore`:

```python
# before
from kym.storage.base import KnowledgeStore

# after
from kym.storage.base import KnowledgeStore
from kym.storage.sqlite import SqliteStore
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/kyh_triage/test_context.py -v`
Expected: PASS (all existing tests + the new one)

- [ ] **Step 5: Modify `kyh_triage/cli.py` to add `--vinmec`**

Add the flag to the mutually-exclusive group (`cli.py:195-206`):

```python
# before
    store_group = parser.add_mutually_exclusive_group()
    store_group.add_argument(
        "--ddxplus",
        action="store_true",
        help="use the real ingested DDXPlus store instead of the curated demo schema",
    )
    store_group.add_argument(
        "--noisy-or",
        action="store_true",
        help="use the multi-disease noisy-OR kernel over the real DDXPlus store"
        " instead of NaiveBayesKernel",
    )
    return parser.parse_args(argv)

# after
    store_group = parser.add_mutually_exclusive_group()
    store_group.add_argument(
        "--ddxplus",
        action="store_true",
        help="use the real ingested DDXPlus store instead of the curated demo schema",
    )
    store_group.add_argument(
        "--noisy-or",
        action="store_true",
        help="use the multi-disease noisy-OR kernel over the real DDXPlus store"
        " instead of NaiveBayesKernel",
    )
    store_group.add_argument(
        "--vinmec",
        action="store_true",
        help="use the LLM-ingested Vinmec store (see scripts/vinmec_ingest.py)"
        " instead of the curated demo schema",
    )
    return parser.parse_args(argv)
```

Change `main()`'s mode selection and prelude condition (`cli.py:247-271`):

```python
# before
def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    mode: context.Mode = "noisy_or" if args.noisy_or else "ddxplus" if args.ddxplus else "demo"
    if mode != "demo":
        print(_CLEAR + _header())
        print("\n Building store from real DDXPlus data (cached after first run)...")
    ctx = context.build_context(mode)

    # 1. Emergency pre-screen (with fat-finger confirmation) -- opt-in via --full.
    print(_CLEAR + _header())
    if args.full:
        rc = _run_prescreen()
        if rc is not None:
            return rc

    # 2. Belief-driven questioning with a live top-k.
    session = ctx.engine.start_session(SessionMode.GUESS)
    if mode != "demo":
        session = _run_ddxplus_prelude(ctx.engine, session, ctx.store, ctx.prompts)
        if session is None:
            print("\n (ended)")
            return 0
    return _run_triage_loop(
        ctx.engine, session, ctx.names, ctx.prompts, use_margin_stop=args.ddxplus
    )

# after
def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    mode: context.Mode = (
        "noisy_or"
        if args.noisy_or
        else "ddxplus"
        if args.ddxplus
        else "vinmec"
        if args.vinmec
        else "demo"
    )
    uses_ddxplus_prelude = mode in ("ddxplus", "noisy_or")
    if mode != "demo":
        print(_CLEAR + _header())
        print("\n Building store...")
    ctx = context.build_context(mode)

    # 1. Emergency pre-screen (with fat-finger confirmation) -- opt-in via --full.
    print(_CLEAR + _header())
    if args.full:
        rc = _run_prescreen()
        if rc is not None:
            return rc

    # 2. Belief-driven questioning with a live top-k.
    session = ctx.engine.start_session(SessionMode.GUESS)
    if uses_ddxplus_prelude:
        session = _run_ddxplus_prelude(ctx.engine, session, ctx.store, ctx.prompts)
        if session is None:
            print("\n (ended)")
            return 0
    return _run_triage_loop(
        ctx.engine, session, ctx.names, ctx.prompts, use_margin_stop=args.ddxplus or args.vinmec
    )
```

(The SEX-question + common-symptom-checklist prelude is DDXPlus-specific — a Vinmec store has neither a `SEX` attribute nor DDXPlus's antecedent structure, so it must be skipped for `"vinmec"`, unlike the old `if mode != "demo"` condition which ran it for every non-demo mode. `use_margin_stop` keeps its original meaning exactly for `--ddxplus`/`--noisy-or` — note the original code already only set it from `args.ddxplus`, not `args.noisy_or`, presumably because `NoisyORKernel` has its own differential-stability stopping condition and doesn't need the app-layer margin check. `--vinmec` uses `NaiveBayesKernel` just like `--ddxplus` and shares the same unreachable-confidence-threshold concern documented at the top of this file, so it's added alongside `args.ddxplus`, not alongside `args.noisy_or`.)

- [ ] **Step 6: Run the full test suite and lint**

Run: `pytest -q && ruff check kyh_triage tests scripts && ty check kym`
Expected: all tests pass, no lint/type errors.

- [ ] **Step 7: Commit**

```bash
git add kyh_triage/context.py kyh_triage/cli.py tests/kyh_triage/test_context.py
git commit -m "feat(kyh_triage): add vinmec session mode and --vinmec CLI flag"
```

---

## Self-Review Notes

- **Spec coverage:** every section of `2026-07-24-kyh-vinmec-symptom-kb-design.md` maps to a task — LLM module (Tasks 1–2), the five pipeline stages (Tasks 4–8), orchestration (Task 9), engine integration (Task 10). The design's "no hierarchy" decision is enforced in Task 8 (`precondition=None` unconditionally) and restated in Global Constraints. The design's already-existing IG regression coverage is called out explicitly rather than duplicated.
- **Placeholder scan:** none — every step has complete, runnable code; the one place a external SDK call is involved (`GeminiProvider.generate_content`, `client.models.embed_content`), the surrounding retry/parsing logic is fully implemented and tested via an injected fake, and the one genuinely untestable piece (`scripts/vinmec_ingest.py`) has its lack of automated coverage explained, not hidden.
- **Type consistency:** `ArticleExtraction`/`SymptomMention` (Task 5) field names match their use in `aggregate.py` (Task 7) and `run.py` (Task 9); `CanonicalEntity` (Task 6) field names match `build.py` (Task 8) and `context.py` (Task 10); `default_cache_dir()`/`build_store()` signatures (Task 8) match their calls in `run.py` (Task 9) and `context.py` (Task 10).
