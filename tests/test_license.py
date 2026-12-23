"""Fast checks of the license option."""

import hashlib
import html
import json
import re
import tomllib
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml
from cookiecutter.exceptions import FailedHookException
from cookiecutter.main import cookiecutter
from helpers import COMBINATIONS, FRAMEWORKS, LICENSES, TEMPLATE, generate_project, run_wrapper

TEXTS = TEMPLATE / "{{ cookiecutter.__repo_name }}" / "licenses"
SOURCES = json.loads((TEXTS / "sources.json").read_text(encoding="utf-8"))
# The license name and the identifier in pyproject.toml.
GRANTED = {
    "MIT": ("MIT License", "MIT"),
    "Apache-2.0": ("Apache License 2.0", "Apache-2.0"),
    "MITNC-1.0": ("MIT + No Claude License 1.0", "LicenseRef-MITNC-1.0"),
}
HOLDERS = [
    "Test Team",
    "Peña, Núñez & Søn",
    'Acme "Data" O\'Neil, Inc.',
    "C:\\new <info@example.org> 🚀",
]


def test_stored_texts_match_their_checksums() -> None:
    assert list(SOURCES) == LICENSES[1:] == list(GRANTED)
    assert {path.name for path in TEXTS.iterdir()} == {
        "sources.json",
        *(source["file"] for source in SOURCES.values()),
    }
    for name, source in SOURCES.items():
        assert source["file"] == f"{name}.txt"
        assert source["source"].startswith("https://")
        date.fromisoformat(source["retrieved"])
        assert hashlib.sha256((TEXTS / source["file"]).read_bytes()).hexdigest() == source["sha256"]
    assert re.search(r"/the-shop/mitnc/[0-9a-f]{40}/LICENSE$", SOURCES["MITNC-1.0"]["source"])


def test_licenses_rotate_over_the_combinations() -> None:
    for name in LICENSES:
        chosen = [answers for answers in COMBINATIONS if answers["license"] == name]
        assert len(chosen) >= 6
        assert {answers["framework"] for answers in chosen} == set(FRAMEWORKS)
        assert {answers["docs"] for answers in chosen} == {"mkdocs", "none"}


@pytest.mark.parametrize("holder", HOLDERS)
@pytest.mark.parametrize("name", LICENSES)
def test_every_file_agrees(name: str, holder: str, tmp_path: Path) -> None:
    answers = {"project_name": "Trial", "license": name, "copyright_holder": holder}
    result = run_wrapper(answers | {"copyright_year": "2025"}, tmp_path)
    assert result.returncode == 0, result.stderr
    project = Path(result.stdout.strip())
    statement = f"Copyright (c) 2025 {holder}"
    title, identifier = GRANTED.get(name, ("No license granted", None))

    metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert metadata.get("license") == identifier
    readme = (project / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## License\n")[1]
    assert f"\n{statement}\n" in section
    card = (project / "reports/model-card.md").read_text(encoding="utf-8")
    assert f"- **Project license:** {title}\n- **Copyright:** {statement}\n" in card
    site = yaml.safe_load((project / "mkdocs.yml").read_text(encoding="utf-8"))
    assert html.unescape(site["copyright"]) == f"{statement} | {title}"
    assert not re.search(r"[<>\"']", site["copyright"])
    record = json.loads((project / ".template-answers.json").read_text(encoding="utf-8"))
    assert record["answers"]["copyright_holder"] == holder
    assert not (project / "THIRD_PARTY_NOTICES.md").exists()
    assert not (project / "NOTICE").exists()
    assert not (project / "licenses").exists()

    if name == "none":
        assert "license-files" not in metadata
        assert metadata["classifiers"] == ["Private :: Do Not Upload"]
        assert not (project / "LICENSE").exists()
        assert "No license is granted" in section and "](LICENSE)" not in section
        return
    assert metadata["license-files"] == ["LICENSE"]
    assert "classifiers" not in metadata
    assert f"[{title}](LICENSE)" in section
    assert ("`NOTICE`" in section) == (name == "Apache-2.0")
    official = (TEXTS / f"{name}.txt").read_bytes().split(b"\n")
    written = (project / "LICENSE").read_bytes().split(b"\n")
    changed = [new for old, new in zip(official, written, strict=True) if old != new]
    assert changed == ([] if name == "Apache-2.0" else [statement.encode()])


def test_no_license_leaves_no_trace(tmp_path: Path) -> None:
    project = generate_project(tmp_path)
    words = r"\bMIT\b|MITNC|Apache|SPDX|LicenseRef|Anthropic|hereby grant"
    for path in project.rglob("*"):
        if path.is_file():
            assert not re.search(words, path.read_text(encoding="utf-8"), re.IGNORECASE), path


BAD_ANSWERS = [
    ({"license": "GPL-3.0"}, "Valid values: none, MIT, Apache-2.0, MITNC-1.0"),
    ({"license": "mit"}, "Valid values: none, MIT, Apache-2.0, MITNC-1.0"),
    ({"license": "Apache"}, "Valid values: none, MIT, Apache-2.0, MITNC-1.0"),
    ({"license": "MITNC"}, "Valid values: none, MIT, Apache-2.0, MITNC-1.0"),
    ({"license": "MIT", "copyright_holder": ""}, "copyright_holder"),
    ({"license": "MIT", "copyright_holder": "  "}, "copyright_holder"),
    ({"license": "MIT", "author_name": "Your Name"}, "copyright_holder"),
    ({"license": "Apache-2.0", "copyright_holder": "[name of copyright owner]"}, "needs"),
    ({"license": "MITNC-1.0", "copyright_holder": "<copyright holders>"}, "needs"),
    *(
        ({"copyright_holder": f"A{character}B"}, "copyright_holder: invalid value")
        for character in ("\n", "\r", "\x85", "\u2028")
    ),
    ({"copyright_holder": "Team\n"}, "copyright_holder: invalid value"),
    *(
        ({"copyright_year": year}, "Four digits")
        for year in ("26", "20266", "abcd", "2026\n", 2026)
    ),
]


@pytest.mark.parametrize(("answers", "expected"), BAD_ANSWERS)
def test_rejected_answers(answers: dict[str, Any], expected: str, tmp_path: Path) -> None:
    result = run_wrapper({"project_name": "Trial", "author_name": "Team"} | answers, tmp_path)
    assert result.returncode != 0
    assert expected in result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "answers",
    [
        {"license": "MIT"},
        {"license": "MIT", "copyright_holder": "TODO"},
        {"copyright_holder": "A\nB"},
        {"copyright_year": "26"},
    ],
)
def test_plain_cookiecutter_checks_the_copyright(answers: dict[str, str], tmp_path: Path) -> None:
    with pytest.raises(FailedHookException):
        cookiecutter(
            str(TEMPLATE),
            no_input=True,
            extra_context=answers,
            output_dir=str(tmp_path / "out"),
            default_config={"replay_dir": str(tmp_path / "replay")},  # type: ignore[arg-type]
        )


def test_missing_year_is_filled_in_and_recorded(tmp_path: Path) -> None:
    before = date.today().year
    project = generate_project(tmp_path, license="MIT")
    record = json.loads((project / ".template-answers.json").read_text(encoding="utf-8"))
    year = record["answers"]["copyright_year"]
    assert before <= int(year) <= date.today().year
    assert f"Copyright (c) {year} Test Team\n" in (project / "LICENSE").read_text("utf-8")


@pytest.mark.parametrize("name", LICENSES)
def test_same_answers_give_identical_files(name: str, tmp_path: Path) -> None:
    first, second = (
        generate_project(tmp_path / folder, license=name, copyright_year="2024") for folder in "ab"
    )
    contents = [
        {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
        for root in (first, second)
    ]
    assert contents[0] == contents[1]


def test_agent_instructions_describe_every_license() -> None:
    text = (TEMPLATE / "AGENTS.md").read_text(encoding="utf-8")
    assert "| | " + " | ".join(f"`{name}`" for name in LICENSES) + " |" in text
