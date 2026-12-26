"""Coverage-floor configuration and a real failing negative control."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _configured_floor() -> int:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r"^fail_under\s*=\s*(\d+)\s*$", text, re.MULTILINE)
    assert match, "pyproject.toml has no coverage fail_under"
    return int(match.group(1))


def test_coverage_floor_matches_ci_flag() -> None:
    floor = _configured_floor()
    workflow = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert f"--cov-fail-under={floor}" in workflow
    philosophy = (ROOT / "docs/testing_philosophy.md").read_text(encoding="utf-8")
    assert f"**{floor}%**" in philosophy


def test_coverage_floor_produces_a_real_failure_below_threshold(tmp_path: Path) -> None:
    floor = _configured_floor()
    (tmp_path / "tiny.py").write_text("VALUE = 1\n\n\ndef unused():\n    return 2\n", encoding="utf-8")
    (tmp_path / "test_tiny.py").write_text(
        "import tiny\n\n\ndef test_value():\n    assert tiny.VALUE == 1\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "test_tiny.py",
            "--cov=tiny",
            f"--cov-fail-under={floor + 1}",
            "-p",
            "no:cacheprovider",
            "-q",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode != 0
    assert "1 passed" in result.stdout
    output = result.stdout + result.stderr
    assert f"Required test coverage of {floor + 1}% not reached" in output
