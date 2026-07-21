import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "play.py"


def test_play_runs_a_session_to_completion_with_piped_answers() -> None:
    # Pipe "1" (always pick value_space[0]="yes") enough times to exhaust the
    # 6 questions, then the loop stops by exhaustion/confidence.
    answers = "1\n1\n1\n1\n1\n1\n1\n1\n"
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        input=answers,
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, f"play failed:\n{result.stdout}\n{result.stderr}"
    assert "Result:" in result.stdout
