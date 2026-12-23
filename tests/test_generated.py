"""Fast checks of all 34 combinations: 25 of data type, task and framework, and 9 r2r pairs.

Nothing is installed.
"""

import ast
import json
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from helpers import (
    COMBINATIONS,
    LICENSES,
    PRETRAINED_PAIRS,
    R2R_COMBINATIONS,
    combination_id,
    generate_project,
)

MODULE = "test_project"
COMMON_FILES = {
    ".env.example",
    ".github/workflows/ci.yml",
    ".gitignore",
    ".template-answers.json",
    "AGENTS.md",
    "CLAUDE.md",
    "CUSTOMIZE.md",
    "Makefile",
    "README.md",
    "configs/evaluation.yaml",
    "configs/training.yaml",
    *(f"data/{name}/.gitkeep" for name in ("raw", "interim", "processed", "external")),
    "models/.gitkeep",
    "notebooks/.gitkeep",
    "project_brief.yaml",
    "pyproject.toml",
    "references/data-dictionary.md",
    "reports/figures/.gitkeep",
    "reports/model-card.md",
    "tests/conftest.py",
    *(
        f"tests/test_{name}.py"
        for name in ("brief", "dataset", "evaluation", "guardrails", "pipeline", "tracking")
    ),
    *(
        f"{MODULE}/{name}.py"
        for name in (
            "__init__",
            "brief",
            "config",
            "dataset",
            "evaluation",
            "features",
            "plots",
            "tracking",
            "modeling/__init__",
            "modeling/model",
            "modeling/predict",
            "modeling/train",
        )
    ),
}
OPTION_FILES = {
    **{name: {"LICENSE"} for name in LICENSES if name != "none"},
    "pytorch": {f"{MODULE}/modeling/network.py", "tests/test_network.py"},
    "dvc": {"dvc.yaml", ".dvcignore", ".dvc/config", ".dvc/.gitignore"},
    "mkdocs": {
        "mkdocs.yml",
        f"{MODULE}/docs_results.py",
        "tests/test_docs_results.py",
        *(
            f"docs/{name}.md"
            for name in (
                "api",
                "data-dictionary",
                "getting-started",
                "index",
                "model-card",
                "pipeline",
            )
        ),
    },
}
MEDIA = ("image", "text", "audio")
# These files need two choices.
MEDIA_FILES = {f"{MODULE}/samples.py"}
PRETRAINED_FILES = {f"{MODULE}/modeling/pretrained.py", "tests/test_pretrained.py"}
MEDIA_NETWORK_FILES = {f"{MODULE}/modeling/encoder.py", "tests/test_encoder.py"}
R2R_FILES = {
    *(f"{MODULE}/{name}.py" for name in ("files", "resources", "review", "synthetic")),
    *(f"{MODULE}/modeling/{name}.py" for name in ("encoder", "decoder")),
    "tests/test_review.py",
}
# Words that may only appear if the option was chosen.
OPTION_WORDS: dict[str | tuple[str, ...], str] = {
    "MIT": r"\bMIT License|\"MIT\"",
    "Apache-2.0": r"apache",
    "MITNC-1.0": r"MITNC|no claude|anthropic",
    "classification": r"classif(?!iers = \[\"Private ::)|roc_|probabilit|confusion|decision_threshold|churn|log_loss",
    "regression": r"residual|r2_score|\br2\b|\bridge\b|next_month",
    "forecasting": r"forecast|horizon|\blag_|\bmase\b|\bwape\b|season|naive|backtest|time.?series(?!split)",
    "anomaly_detection": r"anomal|isolation|z_score|z-score|alert|unusual|review_list",
    "clustering": r"cluster|silhouette|k_means|k-means|kmeans|davies|group_size|group_profile|centers",
    # Several tasks share these words.
    ("anomaly_detection", "clustering"): r"autoencoder(?!kl)",
    ("regression", "forecasting"): r"regressor|rmse",
    ("classification", "anomaly_detection"): r"average_precision|threshold",
    ("classification", "regression"): r"TabularEstimator|baseline_dummy|tenure",
    "tabular": r"\btabular|fictional customer|demo_customer|\bpayments?\b",
    "image": r"torchvision|pillow|\bPIL\b|pixel(?!shuffle)|\bexif|\bcamera",
    "text": r"tf-?idf|vocabular|tokeniz|\bopinion|unicode_form",
    "audio": r"soundfile|torchaudio|spectrogram|\bmel_|\bmono\b|waveform|microphone|\bhertz",
    "r2r": r"\br2r\b|\b[TIA]2[TIA]\b|\bchrf\b|griffin|flow matching|generated_training|make review",
    (
        *MEDIA,
        "r2r",
    ): r"manifest|sample_id|samples\.py|validation_split|baseline_simple|languages|recording_cond",
    # Only networks on images, text and audio can start from a pretrained model.
    "pretrained": r"fetch.model|transformers|hugging|\bpeft\b|diffusers",
    ("pretrained", "r2r"): r"safetensors|(?<!ipynb_)checkpoint",
    "media network": r"AGENT:EXTEND augmentation",
    "pytorch": r"torch|cuda|\bmps\b|lightning\.ai|\bgpu-|neural|network\.py",
    "mlflow": r"mlflow",
    "wandb": r"wandb|w&b|weights & biases",
    "dvc": r"dvc",
    "mkdocs": r"mkdocs|mkdocstrings|pymdown|docs_results|make docs|docs/|site/",
}
BASE_COMMANDS = {
    *("help", "setup", "data", "features", "train", "evaluate", "predict", "promote"),
    *("lint", "typecheck", "test", "check", "pipeline"),
}


@pytest.fixture(scope="module", params=[*COMBINATIONS, *R2R_COMBINATIONS], ids=combination_id)
def generated(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, set[str]]:
    """A generated project and its chosen options."""
    project = generate_project(tmp_path_factory.mktemp("generated"), **request.param)
    chosen = set(request.param.values()) - {"none"}
    if "r2r" in chosen:
        pair = (request.param["input_resource"], request.param["output_resource"])
        chosen |= {"pretrained"} if pair in PRETRAINED_PAIRS else set()
        chosen |= {"chat template"} if pair == ("image", "text") else set()
    elif chosen & {*MEDIA} and "pytorch" in chosen:
        chosen |= {"media network", "pretrained"}
    return project, chosen


def files(project: Path) -> list[Path]:
    return [path for path in project.rglob("*") if path.is_file()]


def test_files(generated: tuple[Path, set[str]]) -> None:
    project, chosen = generated
    expected = COMMON_FILES.union(*(OPTION_FILES.get(option, set()) for option in chosen))
    if "r2r" in chosen:
        expected |= R2R_FILES | {f"{MODULE}/{name}.py" for name in chosen & {*MEDIA}}
    elif chosen & {*MEDIA}:
        expected |= MEDIA_FILES
    if "media network" in chosen:
        expected |= MEDIA_NETWORK_FILES
    if "pretrained" in chosen:
        expected |= PRETRAINED_FILES
    assert {path.relative_to(project).as_posix() for path in files(project)} == expected
    assert not [path for path in project.rglob("*") if path.is_dir() and not any(path.iterdir())]


def test_nothing_remains_from_other_options(generated: tuple[Path, set[str]]) -> None:
    project, chosen = generated
    forbidden = "|".join(
        words
        for options, words in OPTION_WORDS.items()
        if not chosen & ({options} if isinstance(options, str) else {*options})
    )
    found = []
    for path in files(project):
        name = path.relative_to(project).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if match := re.search(forbidden, f"{line}", re.IGNORECASE):
                found.append(f"{name}:{number}: {match[0]}")
    assert not found


def test_no_template_syntax_remains(generated: tuple[Path, set[str]]) -> None:
    project, chosen = generated
    pattern = re.compile(r"(?<!\$)\{\{|\{%|\{#|cookiecutter\.\w")
    found = {path.name for path in files(project) if pattern.search(path.read_text("utf-8"))}
    # The tiny image-and-text model in this test needs a chat template, which is also Jinja.
    assert found == ({"test_pretrained.py"} if "chat template" in chosen else set())
    assert "${{ github.ref }}" in (project / ".github/workflows/ci.yml").read_text("utf-8")


def test_syntax_and_style(generated: tuple[Path, set[str]]) -> None:
    project, _ = generated
    for path in files(project):
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            ast.parse(text)
        elif path.suffix == ".toml":
            tomllib.loads(text)
        elif path.suffix in {".yaml", ".yml"}:
            assert isinstance(yaml.safe_load(text), dict)
        elif path.suffix == ".json":
            json.loads(text)
        # LICENSE keeps the official text, byte for byte; test_license.py compares it.
        assert text.endswith("\n") or not text or path.name == "LICENSE", path
    for command in (["check"], ["format", "--check"]):
        result = subprocess.run(
            ["ruff", *command, "--no-cache", "."], cwd=project, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_dependencies_match_the_options(generated: tuple[Path, set[str]]) -> None:
    project, chosen = generated
    content = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    groups = content["dependency-groups"]
    assert set(groups) == {"dev"} | ({"cpu", "gpu"} if "pytorch" in chosen else set()) | (
        {"docs"} if "mkdocs" in chosen else set()
    )
    assert set(content["tool"]["uv"]["default-groups"]) == set(groups) - {"gpu"}
    names = {re.split(r"[\[<>=]", text)[0] for text in content["project"]["dependencies"]}
    assert ("mlflow" in names, "wandb" in names) == ("mlflow" in chosen, "wandb" in chosen)
    assert any(text.startswith("dvc") for text in groups["dev"]) == ("dvc" in chosen)
    assert content["project"]["requires-python"] == "==3.12.*"
    # uv fails if a source is given for a package that the project does not use.
    extra = {"image": "torchvision", "audio": "torchaudio"}
    torch = {"torch"} | {package for option, package in extra.items() if option in chosen}
    sources = set(content["tool"]["uv"].get("sources", {}))
    assert sources == (torch if "pytorch" in chosen else set())
    for group in {"cpu", "gpu"} & set(groups):
        assert {text.split("==")[0] for text in groups[group]} == torch
    assert ("pillow" in names, "soundfile" in names) == ("image" in chosen, "audio" in chosen)
    assert ("transformers" in names) == ("pretrained" in chosen)
    r2r = chosen & {"r2r"}
    assert ("peft" in names) == bool(r2r and "pretrained" in chosen)
    assert ("sacrebleu" in names) == bool(
        r2r and "chrf" in (project / "project_brief.yaml").read_text()
    )
    drawing = (project / f"{MODULE}/modeling/pretrained.py").exists() and "diffusers" in (
        project / f"{MODULE}/modeling/pretrained.py"
    ).read_text(encoding="utf-8")
    assert ("diffusers" in names, "accelerate" in names) == (drawing, drawing)


def test_make_commands(generated: tuple[Path, set[str]]) -> None:
    project, chosen = generated
    expected = set(BASE_COMMANDS)
    if "mkdocs" in chosen:
        expected |= {"docs", "docs-serve"}
    if "pytorch" in chosen:
        expected |= {"setup-gpu", "gpu-check"}
    if "pretrained" in chosen:
        expected.add("fetch-model")
    if "r2r" in chosen:
        expected.add("review")
    output = subprocess.run(["make"], cwd=project, capture_output=True, text=True, check=True)
    assert {line.split()[0] for line in output.stdout.splitlines()} == expected
    makefile = (project / "Makefile").read_text(encoding="utf-8")
    assert not re.findall(r"uv run (?!--no-sync)", makefile)
    if "dvc" in chosen:
        assert makefile.count("$(REPRO)") == 5
        assert "configs/training.yaml" not in makefile


def test_extension_points_match_customize(generated: tuple[Path, set[str]]) -> None:
    project, chosen = generated
    marked = [
        match
        for path in files(project)
        if path.name != "CUSTOMIZE.md"
        for match in re.findall(
            r"(?:# |<!-- )AGENT:EXTEND ([a-z-]+)", path.read_text(encoding="utf-8")
        )
    ]
    customize = (project / "CUSTOMIZE.md").read_text(encoding="utf-8")
    sections = re.split(r"^## `([a-z-]+)`$", customize, flags=re.MULTILINE)
    described: dict[str, Any] = dict(zip(sections[1::2], sections[2::2], strict=True))
    assert sorted(marked) == sorted(described)
    assert len(described) == 8 + ("clustering" in chosen) + ("media network" in chosen)
    for text in described.values():
        for part in ("Goal", "Files", "Constraints", "Done when"):
            assert f"- **{part}:**" in text


def test_agent_instructions(generated: tuple[Path, set[str]]) -> None:
    project, _ = generated
    assert (project / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md\n"
    assert len((project / "AGENTS.md").read_text(encoding="utf-8").splitlines()) <= 120
