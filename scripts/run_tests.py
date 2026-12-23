"""Run the template's tests, save the complete output and write a short result file."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

TEMPLATE = Path(__file__).resolve().parents[1]
# With `-s` and `-rP`, the log also has the output of the tests that pass.
SUITES = {
    "fast": ["-n", "auto", "-rP"],
    "focused": ["-m", "focused", "-n", "2", "-rP"],
    "full": ["-m", "full", "-s"],
}


def main() -> None:
    """Run what the options ask for, print two lines, and fail unless every test passed."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--suite", choices=SUITES)
    group.add_argument("--test", action="append", metavar="ID", help="can be repeated")
    parser.add_argument("--project", metavar="NAME", help="part of the ID of one full test")
    parser.add_argument("--logs", type=Path, default=TEMPLATE / ".test-logs")
    options = parser.parse_args()
    if (options.suite == "full") != bool(options.project):
        parser.error("--suite full needs --project, and only --suite full accepts it")

    if options.test:
        # The empty marker also selects focused and full tests.
        arguments = ["-m", "", "-s", *options.test]
    else:
        arguments = SUITES[options.suite] + (["-k", options.project] if options.project else [])
    run_id = f"{datetime.now():%Y%m%d-%H%M%S-%f}-{options.project or options.suite or 'test'}"
    folder = options.logs.resolve() / run_id
    folder.mkdir(parents=True)

    about = {"run_id": run_id, "suite": options.suite or "test", "project": options.project}
    result = about | run_pytest(arguments, folder)
    # Whoever waits for this file must never see half of it.
    partial = folder / "result.partial"
    partial.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    partial.replace(folder / "result.json")

    totals = ", ".join(f"{len(result[name])} {name}" for name in ("passed", "failed", "skipped"))
    print(folder / "result.json")
    print(f"{result['status']}: {totals}, in {result['duration_seconds']:.0f} s")
    raise SystemExit(result["status"] != "PASS")


def run_pytest(arguments: Sequence[str], folder: Path) -> dict[str, Any]:
    """Run pytest once and describe the result; a crash or an empty run is a failure."""
    report, log = folder / "junit.xml", folder / "output.log"
    command = [sys.executable, "-m", "pytest", *arguments]
    command += ["-o", "junit_family=xunit1", f"--junitxml={report}"]
    result: dict[str, Any] = {"status": "FAIL", "started": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}
    result |= describe_code()
    start = time.monotonic()
    with log.open("wb") as stream:
        code = subprocess.run(
            command, cwd=TEMPLATE, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream
        ).returncode
    result["duration_seconds"] = round(time.monotonic() - start, 1)
    result["commands"] = [{"command": shlex.join(command), "exit_code": code}]
    result["log"] = str(log)
    result |= read_report(report)

    if code not in (0, 1) or (code == 1 and not result["failed"]):
        lines = log.read_text(encoding="utf-8", errors="replace").split("\n")
        last = next((line for line in reversed(lines) if line.strip()), "no output")
        text = "no tests ran" if code == 5 else f"pytest stopped with exit code {code}: {last}"
        result["failures"].append({"test": "pytest", "file": None, "line": None, "error": text})
    elif not result["passed"] and not result["failed"]:
        result["failures"].append(
            {"test": "pytest", "file": None, "line": None, "error": "no tests ran"}
        )
    if code == 0 and not result["failures"]:
        result["status"] = "PASS"
    return result


def describe_code() -> dict[str, Any]:
    """Identify the tested code, also when it is not committed."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=TEMPLATE, capture_output=True, text=True, check=True
        ).stdout

    digest = hashlib.sha256()
    for name in sorted(set(git("ls-files", "-z", "-co", "--exclude-standard").split("\0")) - {""}):
        if (path := TEMPLATE / name).is_file():
            digest.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
    return {
        "commit": git("rev-parse", "HEAD").strip(),
        "uncommitted_changes": bool(git("status", "--porcelain")),
        "files_sha256": digest.hexdigest(),
    }


def read_report(report: Path) -> dict[str, Any]:
    """Read the tests, their scores and the first error of each failure from pytest's report."""
    result: dict[str, Any] = {name: [] for name in ("passed", "failed", "skipped", "failures")}
    result["scores"] = {}
    try:
        cases = list(ElementTree.parse(report).iter("testcase"))
    except (OSError, ElementTree.ParseError):
        return result  # A crash; the caller reports it.
    for case in cases:
        name = "::".join(filter(None, (case.get("file"), case.get("name"))))
        scores = {
            item.attrib["name"].removeprefix("score:"): json.loads(item.attrib["value"])
            for item in case.iter("property")
            if item.attrib["name"].startswith("score:")
        }
        if scores:
            result["scores"][name] = scores
        problems = [*case.findall("failure"), *case.findall("error")]
        if problems:
            # A test that fails and also breaks its cleanup has two entries in the report.
            if name not in result["failed"]:
                result["failed"].append(name)
                result["failures"].append({"test": name, **describe_failure(problems[0])})
        elif (skipped := case.find("skipped")) is not None:
            result["skipped"].append({"test": name, "reason": skipped.get("message", "")})
        else:
            result["passed"].append(name)
    return result


def describe_failure(problem: ElementTree.Element) -> dict[str, Any]:
    """Find the place and the first error of a failure."""
    text = problem.text or ""
    message = problem.get("message") or text
    if message == "collection failure":
        # The file could not be imported. Only the text has the reason, marked with an E.
        message = "\n".join(re.findall(r"^E +(.+)", text, re.MULTILINE)) or text
    lines = [line for line in message.split("\n") if line.strip()]
    error = lines[0].strip() if lines else "no message"
    # If a command failed, the message starts with the command, and its output has the reason.
    reason = next((line for line in lines[1:] if re.search(r"error|failed", line, re.I)), "")
    places = re.findall(r"^(\S+?\.py):(\d+): ", text, re.MULTILINE)
    file, line = places[-1] if places else (None, None)
    return {
        "file": file,
        "line": int(line) if line else None,
        "error": f"{error[:200]} | {reason.strip()[:200]}" if reason else error[:200],
    }


if __name__ == "__main__":
    main()
