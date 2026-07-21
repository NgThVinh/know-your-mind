import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "toy_seed.py"


def test_toy_seed_converges_all_animals() -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, f"smoke run failed:\n{result.stdout}\n{result.stderr}"
    assert "6/6 objects converged" in result.stdout
