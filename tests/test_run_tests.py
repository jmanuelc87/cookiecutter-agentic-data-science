"""`scripts/run_tests.py` never reports a pass if a test failed, pytest crashed or nothing ran."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import TEMPLATE, clean_environment

CASES = {
    "passed": ("def test_a(): pass\n", None),
    "failed": ("def test_a(): pass\ndef test_b():\n    assert 1 == 2\n", "assert 1 == 2"),
    "crashed": ("import os\ndef test_a(): os._exit(7)\n", "exit code 7"),
    "broken": ("import missing_module\n", "missing_module"),
    "empty": ("", "no tests ran"),
    "skipped": ("import pytest\n@pytest.mark.skip('later')\ndef test_a(): pass\n", "no tests ran"),
}


@pytest.mark.focused
@pytest.mark.parametrize("case", CASES)
def test_result_file(case: str, tmp_path: Path) -> None:
    content, error = CASES[case]
    file = tmp_path / "test_case.py"
    file.write_text(content, encoding="utf-8")
    script = str(TEMPLATE / "scripts/run_tests.py")
    process = subprocess.run(
        [sys.executable, script, "--test", str(file), "--logs", str(tmp_path / "logs")],
        env=clean_environment(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    path, totals = process.stdout.splitlines()
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    assert Path(result["log"]).exists()
    assert (process.returncode == 0) == (result["status"] == "PASS") == (error is None)
    assert totals.startswith(f"{result['status']}: {len(result['passed'])} passed")
    assert len(result["commit"]) == 40 and result["duration_seconds"] > 0
    [command] = result["commands"]
    assert (command["exit_code"] == 0) == (case in ("passed", "skipped"))
    assert len(result["passed"]) == (case in ("passed", "failed"))
    assert len(result["failed"]) == (case in ("failed", "broken"))
    if error is None:
        assert result["failures"] == []
    else:
        assert error in result["failures"][0]["error"]
    if case == "failed":
        [failure] = result["failures"]
        assert failure["test"].endswith("test_case.py::test_b") and failure["line"] == 3
    if case == "skipped":
        assert result["skipped"][0]["reason"] == "later"
