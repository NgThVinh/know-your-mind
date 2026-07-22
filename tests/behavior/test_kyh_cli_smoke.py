import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cli_defaults_to_triage_only_skipping_red_flag_prescreen() -> None:
    # Default (no --full): straight to triage, no red-flag questions asked.
    # "2" = "probably yes" on the triage graded scale; the loop still
    # terminates via confidence or the MAX_QUESTIONS cap either way.
    answers = "2\n" * 30
    result = subprocess.run(
        [sys.executable, "-m", "kyh_triage.cli"],
        input=answers,
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, f"cli failed:\n{result.stdout}\n{result.stderr}"
    assert "not a diagnosis" in result.stdout.lower()
    assert "chest pain" not in result.stdout.lower()


def test_cli_full_runs_prescreen_then_triage_to_completion() -> None:
    # --full: answer "2" to every question. Red flags are a 2-option scale, so
    # "2" = "no" there, clearing all red flags. Triage questions are a 5-option
    # graded scale, so "2" = "probably yes" there; the loop still terminates via
    # confidence or the MAX_QUESTIONS cap regardless of which answer is chosen.
    # Enough lines to cover the 7 red flags + up to MAX_QUESTIONS triage questions.
    answers = "2\n" * 30
    result = subprocess.run(
        [sys.executable, "-m", "kyh_triage.cli", "--full"],
        input=answers,
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, f"cli failed:\n{result.stdout}\n{result.stderr}"
    assert "not a diagnosis" in result.stdout.lower()
    assert "chest pain" in result.stdout.lower()
