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
