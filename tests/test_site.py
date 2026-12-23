"""Checks of the documentation site and its examples."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from helpers import NO_NETWORK, TEMPLATE, clean_environment, run, run_wrapper

sys.path.insert(0, str(TEMPLATE / "scripts"))

import build_docs
import check_site

CONTEXT = json.loads((TEMPLATE / "cookiecutter.json").read_text(encoding="utf-8"))
PAGES = sorted((TEMPLATE / "docs").glob("**/*.md"))
ADDRESS = "https://example.github.io/repo/"


def read_answers(name: str) -> str:
    return (TEMPLATE / "examples" / name / "answers.json").read_text(encoding="utf-8")


def test_fragments_are_up_to_date(tmp_path: Path) -> None:
    """If this fails, run `make site` and commit `docs/generated`."""

    def contents(folder: Path) -> dict[str, str]:
        files = [path for path in folder.rglob("*") if path.is_file()]
        return {path.relative_to(folder).as_posix(): path.read_text("utf-8") for path in files}

    build_docs.build(tmp_path / "generated")
    assert contents(tmp_path / "generated") == contents(build_docs.FRAGMENTS)


def test_every_option_is_on_the_options_page() -> None:
    text = (TEMPLATE / "docs/all-options.md").read_text(encoding="utf-8")
    for name in CONTEXT["__prompts__"]:
        assert f"\n## `{name}`\n" in text
        assert f'--8<-- "generated/options/{name}.md"' in text


def test_every_example_has_a_page_with_all_its_files() -> None:
    folders = {path.name for path in (TEMPLATE / "examples").iterdir() if path.is_dir()}
    assert folders == set(build_docs.EXAMPLES)
    for name in folders:
        page = (TEMPLATE / "docs/examples" / f"{name}.md").read_text(encoding="utf-8")
        for file in (TEMPLATE / "examples" / name).iterdir():
            assert f'--8<-- "examples/{name}/{file.name}"' in page


@pytest.mark.parametrize("name", build_docs.EXAMPLES)
def test_example_answers_pass_the_dry_run(name: str, tmp_path: Path) -> None:
    result = run_wrapper(read_answers(name), tmp_path, "--dry-run")
    assert result.returncode == 0, result.stderr


@pytest.fixture
def site(tmp_path: Path) -> Path:
    """A copy of everything the site is built from."""
    for name in ("docs", "examples"):
        shutil.copytree(TEMPLATE / name, tmp_path / name)
    shutil.copyfile(TEMPLATE / "mkdocs.yml", tmp_path / "mkdocs.yml")
    return tmp_path


def build_site(folder: Path) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "zensical", "build", "--clean", "--strict"]
    return subprocess.run(command, cwd=folder, capture_output=True, text=True, check=False)


def test_strict_build_and_links(site: Path) -> None:
    result = build_site(site)
    assert result.returncode == 0, result.stdout + result.stderr
    problems, _ = check_site.check(site / "site", check_site.site_url())
    assert not problems
    assert (site / "site/404.html").exists()
    assert not (site / "site/agent-guidelines").exists()
    assert not (site / "site/generated").exists()


@pytest.mark.parametrize(
    "text", ["[a](missing.md)", "[a](why.md#missing)", '--8<-- "generated/missing.txt"']
)
def test_strict_build_notices_mistakes(text: str, site: Path) -> None:
    index = site / "docs/index.md"
    index.write_text(index.read_text("utf-8") + f"\n{text}\n", encoding="utf-8")
    assert build_site(site).returncode != 0


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        ('<a href="missing/">a</a>', "does not exist"),
        ('<a href="/">a</a>', "does not exist"),
        ('<a href="#missing">a</a>', "no such section"),
        ('<script src="https://example.com/a.js"></script>', "another site"),
        ("/Users/someone/project", "a local path"),
        ("someone@example.com", "an email address"),
    ],
)
def test_site_check_notices_mistakes(html: str, expected: str, tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    problems, _ = check_site.check(tmp_path, ADDRESS)
    assert len(problems) == 1 and expected in problems[0]


def test_site_check_accepts_good_links(tmp_path: Path) -> None:
    text = (
        '<p id="a"></p><a href="#a">a</a><a href="/repo/">b</a><a href="https://example.com">c</a>'
    )
    (tmp_path / "index.html").write_text(text, encoding="utf-8")
    assert check_site.check(tmp_path, ADDRESS) == ([], {"https://example.com"})


def test_site_uses_no_plugins() -> None:
    config = yaml.safe_load((TEMPLATE / "mkdocs.yml").read_text(encoding="utf-8"))
    assert "plugins" not in config
    listed = set(re.findall(r"[\w/-]+\.md", str(config["nav"])))
    assert listed == {
        path.relative_to(TEMPLATE / "docs").as_posix()
        for path in PAGES
        if "generated" not in path.parts and path.name != "agent-guidelines.md"
    }


@pytest.mark.full
@pytest.mark.parametrize("name", build_docs.EXAMPLES)
def test_stored_example_works(name: str, tmp_path: Path) -> None:
    result = run_wrapper(read_answers(name), tmp_path)
    assert result.returncode == 0, result.stderr
    project = Path(result.stdout.strip())
    home = tmp_path / "home"
    home.mkdir()
    environment = clean_environment(home)
    run("make setup", project, environment)
    environment |= NO_NETWORK
    run("make check", project, environment)
    run("make pipeline", project, environment)
    if (project / "mkdocs.yml").exists():
        run("make docs", project, environment)
    # The brief on the site is valid, and contains no demo values.
    shutil.copyfile(
        TEMPLATE / "examples" / name / "project_brief.yaml", project / "project_brief.yaml"
    )
    [package] = [path.parent.name for path in project.glob("*/__init__.py")]
    output = run(f"uv run --no-sync python -m {package}.brief", project, environment)
    assert "is valid (status: ready)" in output
