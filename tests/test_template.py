"""Fast checks of the variables, the wrapper and the hooks."""

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from cookiecutter.exceptions import FailedHookException
from cookiecutter.main import cookiecutter
from helpers import (
    COMBINATIONS,
    R2R_COMBINATIONS,
    TEMPLATE,
    combination_id,
    generate_project,
    run_wrapper,
)

CONTEXT = json.loads((TEMPLATE / "cookiecutter.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((TEMPLATE / "answers.schema.json").read_text(encoding="utf-8"))
PUBLIC = {name: value for name, value in CONTEXT.items() if not name.startswith("_")}


def test_schema_matches_cookiecutter_json() -> None:
    assert list(SCHEMA["properties"]) == list(PUBLIC) == list(CONTEXT["__prompts__"])
    assert SCHEMA["additionalProperties"] is False
    for name, value in PUBLIC.items():
        field = SCHEMA["properties"][name]
        assert field.get("enum") == (value if isinstance(value, list) else None)
        assert field["default"] == (value[0] if isinstance(value, list) else value)
        prompt = CONTEXT["__prompts__"][name]
        if isinstance(value, list) and isinstance(prompt, dict):
            assert set(prompt) == {"__prompt__", *value}


def test_versions_match() -> None:
    content = tomllib.loads((TEMPLATE / "pyproject.toml").read_text(encoding="utf-8"))
    assert content["project"]["version"] == CONTEXT["_template_version"]


def test_agent_instructions() -> None:
    assert (TEMPLATE / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md\n"
    text = (TEMPLATE / "AGENTS.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 120
    for name, value in PUBLIC.items():
        assert f"`{name}`" in text
        for choice in value if isinstance(value, list) else []:
            assert f"`{choice}`" in text


@pytest.mark.parametrize(
    ("example", "name", "licensed"),
    [
        ("answers", "customer-churn", False),
        ("answers-with-license", "house-prices", True),
        ("forecasting", "store-sales-forecast", False),
        ("anomaly-detection", "unusual-payments", False),
        ("clustering", "customer-groups", False),
        ("image-classification", "leaf-diseases", False),
        ("text-classification", "support-messages", False),
        ("audio-regression", "pump-wear", False),
        ("text-to-image", "icon-sketches", False),
        ("image-to-audio", "picture-signals", False),
        ("audio-to-text", "workshop-notes", False),
    ],
)
def test_example_answers(example: str, name: str, licensed: bool, tmp_path: Path) -> None:
    text = (TEMPLATE / "examples" / f"{example}.json").read_text(encoding="utf-8")
    result = run_wrapper(text, tmp_path)
    assert result.returncode == 0, result.stderr
    project = Path(result.stdout.strip())
    assert project == tmp_path.resolve() / "out" / name
    assert (project / "LICENSE").exists() == licensed
    record = (project / ".template-answers.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in record and str(TEMPLATE) not in record
    content = json.loads(record)
    assert content["answers"] == json.loads(text)
    assert content["template_version"] == CONTEXT["_template_version"]
    assert set(content) == {"answers", "template_version", "template_commit"}


def test_there_is_one_example_for_every_task_and_data_type() -> None:
    examples = [json.loads(p.read_text("utf-8")) for p in (TEMPLATE / "examples").glob("*.json")]
    tasks = [answers["task"] for answers in examples if answers["data_type"] == "tabular"]
    assert sorted(tasks) == sorted(set(PUBLIC["task"]) - {"r2r"})
    others = [a["data_type"] for a in examples if a["data_type"] not in ("tabular", "none")]
    assert sorted(others) == sorted(set(PUBLIC["data_type"]) - {"tabular", "none"})
    pairs = {(a["input_resource"], a["output_resource"]) for a in examples if a["task"] == "r2r"}
    assert pairs == {("text", "image"), ("image", "audio"), ("audio", "text")}


def test_resources_are_enough_for_r2r(tmp_path: Path) -> None:
    """The wrapper sets the values that do not apply."""
    answers = {"project_name": "Trial", "task": "r2r", "framework": "pytorch"}
    resources = {"input_resource": "text", "output_resource": "audio"}
    result = run_wrapper(answers | resources, tmp_path)
    assert result.returncode == 0, result.stderr
    record = json.loads((tmp_path / "out/trial/.template-answers.json").read_text("utf-8"))
    assert record["answers"]["data_type"] == "none"
    result = run_wrapper({"project_name": "Other"}, tmp_path)
    record = json.loads((tmp_path / "out/other/.template-answers.json").read_text("utf-8"))
    assert record["answers"]["input_resource"] == record["answers"]["output_resource"] == "none"


def test_dry_run_creates_nothing(tmp_path: Path) -> None:
    result = run_wrapper({"project_name": "Trial"}, tmp_path, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        ({"framwork": "pytorch"}, ["framwork", "framework", "data_versioning"]),
        ({"framework": "jax"}, ["framework", "sklearn, pytorch"]),
        ({"task": "ranking"}, ["task", ", ".join(PUBLIC["task"])]),
        ({"task": "clustering", "framework": "pytorch"}, ["framework", "clustering", "sklearn"]),
        ({"data_type": "video"}, ["data_type", ", ".join(PUBLIC["data_type"])]),
        (
            {"data_type": "text", "task": "forecasting"},
            ["task", "text data", "regression with a time split", "tabular"],
        ),
        ({"data_type": "image", "framework": "sklearn"}, ["framework", "image", "Use pytorch"]),
        ({"data_type": "audio"}, ["framework", "audio", "Use pytorch", "already calculated"]),
        ({"data_type": "none"}, ["data_type", "r2r"]),
        ({"task": "r2r", "framework": "pytorch"}, ["input_resource", "output_resource"]),
        (
            {"task": "r2r", "framework": "pytorch", "input_resource": "text"},
            ["output_resource", "text, image, audio"],
        ),
        (
            {"task": "r2r", "input_resource": "text", "output_resource": "text"},
            ["framework", "r2r", "pytorch"],
        ),
        (
            {
                "task": "r2r",
                "framework": "sklearn",
                "input_resource": "text",
                "output_resource": "text",
            },
            ["framework", "r2r", "pytorch"],
        ),
        (
            {
                "task": "r2r",
                "framework": "pytorch",
                "input_resource": "text",
                "output_resource": "text",
                "data_type": "text",
            },
            ["data_type", "r2r"],
        ),
        ({"input_resource": "image"}, ["input_resource", "only", "r2r"]),
        ({"output_resource": "audio"}, ["output_resource", "only", "r2r"]),
        ({"python_version": 3.12}, ["python_version", "3.12, 3.13, 3.14"]),
        ({"description": "{{ cookiecutter }}"}, ["description", "template syntax"]),
        ({"author_name": "{% raw %}"}, ["author_name", "template syntax"]),
        ({"project_name": "a {# b"}, ["project_name", "template syntax"]),
        ({"description": "two\nlines"}, ["description", "one line"]),
        ({"github_owner": "octocat"}, ["github_owner", "@user or @org/team"]),
        ({"project_name": ""}, ["project_name", "Valid values"]),
        ({"project_name": "2024 sales"}, ["project_name", "2024_sales", "identifier"]),
        ({"project_name": "Class"}, ["project_name", "keyword"]),
        ({"project_name": "License"}, ["project_name", "clashes"]),
        ({"project_name": "Data"}, ["project_name", "clashes"]),
        ({"project_name": "Torchaudio"}, ["project_name", "clashes"]),
        ({"project_name": "¡!"}, ["project_name", "identifier"]),
        ({"_torch_version": "1.0"}, ["_torch_version", "unknown option"]),
    ],
)
@pytest.mark.parametrize("options", [[], ["--dry-run"]], ids=["generate", "dry-run"])
def test_invalid_answers(
    answers: dict[str, Any], expected: list[str], options: list[str], tmp_path: Path
) -> None:
    result = run_wrapper({"project_name": "Trial", **answers}, tmp_path, *options)
    assert result.returncode != 0
    for text in expected:
        assert text in result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("{}", "project_name: required"),
        ("[]", "must be a JSON object"),
        ("{", "not valid JSON"),
        ('{"project_name": "A", "project_name": "B"}', "more than once"),
    ],
)
def test_invalid_answers_file(text: str, expected: str, tmp_path: Path) -> None:
    result = run_wrapper(text, tmp_path)
    assert result.returncode != 0
    assert expected in result.stderr


def test_existing_folder_is_never_changed(tmp_path: Path) -> None:
    existing = tmp_path / "out" / "trial"
    existing.mkdir(parents=True)
    result = run_wrapper({"project_name": "Trial"}, tmp_path)
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert not any(existing.iterdir())


def test_personal_config_and_replay_are_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.yaml"
    replay = tmp_path / "replay"
    config.write_text(f"default_context: {{framework: pytorch}}\nreplay_dir: {replay}\n")
    monkeypatch.setenv("COOKIECUTTER_CONFIG", str(config))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    result = run_wrapper({"project_name": "Trial"}, tmp_path)
    assert result.returncode == 0, result.stderr
    record = json.loads((tmp_path / "out/trial/.template-answers.json").read_text("utf-8"))
    assert record["answers"]["framework"] == "sklearn"
    assert not replay.exists()
    assert not (tmp_path / "home").exists()


NAMES = [
    ("Ventas Año-Móvil: 'Q1' & \"Q2\"", "ventas-ano-movil-q1-q2", "ventas_ano_movil_q1_q2"),
    ("pre-paid  churn -- v2", "pre-paid-churn-v2", "pre_paid_churn_v2"),
    ("Über\\Straße №5 “beta” 🚀", "uber-strasse-no5-beta", "uber_strasse_no5_beta"),
    ("A very long project name that uses all of the sixty letters", None, None),
    ("X", "x", "x"),
]


@pytest.mark.parametrize(("name", "repo", "module"), NAMES)
def test_special_characters(
    name: str, repo: str | None, module: str | None, tmp_path: Path
) -> None:
    description = f'Uses "quotes", it\'s: #1, C:\\new, ümlauts & <tags> — {name}'
    owner = "@acme-org/data.team"
    answers = {"project_name": name, "description": description, "author_name": name}
    result = run_wrapper(answers | {"github_owner": owner, "framework": "pytorch"}, tmp_path)
    assert result.returncode == 0, result.stderr
    project = Path(result.stdout.strip())
    if repo and module:
        assert project.name == repo
        assert (project / module / "__init__.py").exists()
    content = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    assert content["project"]["description"] == description
    assert content["project"]["authors"] == [{"name": name}]
    site = yaml.safe_load((project / "mkdocs.yml").read_text(encoding="utf-8"))
    assert (site["site_name"], site["site_description"]) == (name, description)
    owners = (project / ".github/CODEOWNERS").read_text(encoding="utf-8").splitlines()
    assert len(owners) == 7
    for line in owners:
        path, assigned = line.split()
        assert assigned == owner
        # The rule also covers a LICENSE that is added later.
        assert path == "/LICENSE" or (project / path.lstrip("/")).exists()
    for command in (["check"], ["format", "--check"]):
        style = subprocess.run(
            ["ruff", *command, "--no-cache", "."], cwd=project, capture_output=True, text=True
        )
        assert style.returncode == 0, style.stdout


@pytest.mark.parametrize("version", PUBLIC["python_version"])
@pytest.mark.parametrize("answers", [*COMBINATIONS, *R2R_COMBINATIONS], ids=combination_id)
def test_style_for_every_python_version(
    answers: dict[str, str], version: str, tmp_path: Path
) -> None:
    project = generate_project(tmp_path, **answers, python_version=version)
    for command in (["check"], ["format", "--check"]):
        style = subprocess.run(
            ["ruff", *command, "--no-cache", "."], cwd=project, capture_output=True, text=True
        )
        assert style.returncode == 0, style.stdout


def test_plain_cookiecutter_works_and_checks_the_name(tmp_path: Path) -> None:
    options: dict[str, Any] = {"no_input": True, "output_dir": str(tmp_path)}
    options["default_config"] = {"replay_dir": str(tmp_path / "replay")}
    project = Path(cookiecutter(str(TEMPLATE), **options))
    assert (project / "my_data_science_project" / "config.py").exists()
    for name in ("2 fast", "import", "Pandas"):
        with pytest.raises(FailedHookException):
            cookiecutter(str(TEMPLATE), extra_context={"project_name": name}, **options)
    for wrong in (
        {"task": "clustering", "framework": "pytorch"},
        {"data_type": "image", "framework": "sklearn"},
        {"data_type": "text", "task": "forecasting"},
        {"data_type": "none", "task": "r2r", "framework": "pytorch"},
        {"input_resource": "text"},
    ):
        with pytest.raises(FailedHookException):
            cookiecutter(str(TEMPLATE), extra_context={"project_name": "Trial"} | wrong, **options)
    assert {path.name for path in tmp_path.iterdir()} == {project.name, "replay"}


@pytest.mark.parametrize(
    ("data_type", "framework"),
    sorted({(a["data_type"], a["framework"]) for a in COMBINATIONS}),
)
def test_training_and_prediction_steps_are_the_same_for_every_task(
    data_type: str, framework: str, tmp_path: Path
) -> None:
    options = {"data_type": data_type, "framework": framework}
    tasks = [a["task"] for a in COMBINATIONS if options.items() <= a.items()]
    projects = [generate_project(tmp_path / task, task=task, **options) for task in tasks]
    assert len(projects) >= 4
    for name in ("modeling/train.py", "modeling/predict.py", "tracking.py"):
        assert len({(path / "test_project" / name).read_bytes() for path in projects}) == 1


def test_generation_is_deterministic(tmp_path: Path) -> None:
    first = generate_project(tmp_path / "a", framework="pytorch")
    second = generate_project(tmp_path / "b", framework="pytorch")
    names = [path.relative_to(first) for path in first.rglob("*") if path.is_file()]
    assert names
    assert all((first / name).read_bytes() == (second / name).read_bytes() for name in names)


def test_hooks_only_touch_local_files() -> None:
    for hook in (TEMPLATE / "hooks").glob("*.py"):
        text = hook.read_text(encoding="utf-8")
        imports = set(re.findall(r"^(?:from|import) (\w+)", text, flags=re.MULTILINE))
        assert imports <= {"keyword", "sys", "shutil", "pathlib"}


@pytest.mark.parametrize(
    ("data_type", "package", "version"),
    [
        *(("tabular", None, version) for version in PUBLIC["python_version"]),
        ("image", "torchvision", PUBLIC["python_version"][0]),
        ("audio", "torchaudio", PUBLIC["python_version"][-1]),
    ],
)
def test_one_lockfile_covers_every_pytorch_build(
    data_type: str, package: str | None, version: str, tmp_path: Path
) -> None:
    """Needs network access to read package metadata; downloads no PyTorch build."""
    options = {"data_type": data_type, "framework": "pytorch", "python_version": version}
    project = generate_project(tmp_path, **options)
    uv = shutil.which("uv")
    assert uv
    subprocess.run([uv, "lock", "--quiet"], cwd=project, check=True)

    def requirements(group: str, name: str) -> set[str]:
        command = [uv, "export", "--frozen", "--only-group", group, "--no-hashes", "--no-header"]
        output = subprocess.run(command, cwd=project, capture_output=True, text=True, check=True)
        return {line for line in output.stdout.splitlines() if line.startswith(f"{name}==")}

    cuda, mac = CONTEXT["_cuda_index"], "sys_platform == 'darwin'"
    lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
    for name in ("torch", package) if package else ("torch",):
        number = CONTEXT[f"_{name}_version"]
        for group, build in (("cpu", "cpu"), ("gpu", cuda)):
            versions = {}
            for line in requirements(group, name):
                requirement, _, marker = line.partition(" ; ")
                versions["mac" if mac in marker else "linux"] = requirement
            assert versions == {"mac": f"{name}=={number}", "linux": f"{name}=={number}+{build}"}
        sources = {
            p["version"]: p["source"]["registry"] for p in lock["package"] if p["name"] == name
        }
        assert sources == {
            number: "https://pypi.org/simple",
            f"{number}+cpu": "https://download.pytorch.org/whl/cpu",
            f"{number}+{cuda}": f"https://download.pytorch.org/whl/{cuda}",
        }
