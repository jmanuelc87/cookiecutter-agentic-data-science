"""Full tests: install and train one project for each task, and nothing else.

The focused tests at the end install a project but never train a model.
"""

import email
import html
import json
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from helpers import (
    COMBINATIONS,
    DATA_TYPES,
    FRAMEWORKS,
    FULL,
    LICENSES,
    NO_NETWORK,
    TASKS,
    TEMPLATE,
    clean_environment,
    combination_id,
    generate_project,
    run,
)

PYTHON_VERSIONS = json.loads((TEMPLATE / "cookiecutter.json").read_text("utf-8"))["python_version"]

# The IDs, followed by the outputs of each task.
TABULAR_IDS = {
    "forecasting": "demo_store,origin,demo_date,step",
    "anomaly_detection": "demo_payment_id",
}
OUTPUTS = {
    "classification": "prediction,probability_0,probability_1",
    "regression": "prediction",
    "forecasting": "prediction",
    "anomaly_detection": "score,alert",
    "clustering": "group,distance",
}


def test_full_projects_cover_every_value_of_every_option() -> None:
    assert [answers["task"] for answers in FULL] == TASKS
    values = {
        "data_type": DATA_TYPES,
        "framework": FRAMEWORKS,
        "tracking": ["mlflow", "wandb"],
        "data_versioning": ["dvc", "none"],
        "docs": ["mkdocs", "none"],
        "license": LICENSES,
    }
    for name, expected in values.items():
        assert {answers[name] for answers in FULL} == set(expected)
    trained = {(a["data_type"], a["task"], a["framework"]) for a in FULL}
    assert trained <= {(a["data_type"], a["task"], a["framework"]) for a in COMBINATIONS}


@pytest.mark.full
@pytest.mark.parametrize("answers", FULL, ids=combination_id)
def test_project_works_before_customization(answers: dict[str, str], tmp_path: Path) -> None:
    # Spread the supported Python versions over the projects.
    version = PYTHON_VERSIONS[FULL.index(answers) % len(PYTHON_VERSIONS)]
    check_project(answers | {"python_version": version}, tmp_path)


def check_project(answers: dict[str, str], folder: Path) -> None:
    """Install a project, run every command once and look for deliberate mistakes."""
    # The folder is outside any Git repository.
    project = generate_project(folder, **answers)
    home = folder / "home"
    home.mkdir()
    environment = clean_environment(home)
    run("make setup", project, environment)
    assert (project / ".git").exists() == (answers["data_versioning"] == "dvc")

    check_wheel(project, environment, answers["license"])

    environment |= NO_NETWORK
    run("make check", project, environment)
    if answers["docs"] == "mkdocs":
        run("make docs", project, environment)
        assert "no results yet" in (project / "site/generated/results/index.html").read_text()

    run("make pipeline", project, environment)
    check_results(project, answers)
    run("make predict", project, environment)
    predictions = (project / "data/processed/predictions.csv").read_text(encoding="utf-8")
    ids = "sample_id"
    if answers["data_type"] == "tabular":
        ids = TABULAR_IDS.get(answers["task"], "demo_customer_id")
    assert predictions.splitlines()[0] == f"{ids},{OUTPUTS[answers['task']]}"

    if answers["docs"] == "mkdocs":
        check_docs(project, environment)
    if answers["data_versioning"] == "dvc":
        check_dvc(project, environment, answers)
    else:
        assert "Nothing to be done" in run("make pipeline", project, environment)
    if answers["tracking"] == "wandb":
        assert "needs online mode" in run("make promote", project, environment, fails=True)
    else:
        assert "needs a person" in run("make promote", project, environment, fails=True)
    if leaks := LEAKS.get((answers["data_type"], answers["task"])):
        check_guardrails(project, environment, leaks)
    if answers["data_type"] == "tabular" and answers["task"] == "classification":
        check_example_briefs(project, environment)


def check_results(project: Path, answers: dict[str, str]) -> None:
    record = json.loads((project / "reports/run.json").read_text(encoding="utf-8"))
    result, scores = record["result"], record["metrics"]["test"]
    assert result["meets_minimum"]
    assert record["task"] == answers["task"]
    assert record["git"]["commit"] is None
    if answers["data_type"] == "tabular":
        assert result["beats_baselines"]
        return
    # The simple model for the data type may be as good on the easy demo data. The dummy baseline
    # must lose by a margin that does not depend on the seed.
    name = {
        "classification": "baseline_dummy",
        "regression": "baseline_dummy",
        "anomaly_detection": "baseline_random",
        "clustering": "baseline_shuffled",
    }[answers["task"]]
    metric = result["primary_metric"]
    assert result["score"] - scores[name][metric] > 0.2
    print(f"{metric}: { ({name: values[metric] for name, values in scores.items()}) }")


def check_wheel(project: Path, environment: dict[str, str], name: str) -> None:
    output = project.parent / "wheel"
    run(f"uv build --wheel --quiet --out-dir {output}", project, environment)
    [wheel] = output.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        contents = {Path(item).name: item for item in archive.namelist()}
        metadata = email.message_from_bytes(archive.read(contents["METADATA"]))
        classifiers = metadata.get_all("Classifier", [])
        assert not [text for text in classifiers if text.startswith("License ::")]
        if name == "none":
            assert "LICENSE" not in contents
            assert metadata["License-Expression"] is None and metadata["License-File"] is None
            assert "Private :: Do Not Upload" in classifiers
        else:
            identifier = "LicenseRef-MITNC-1.0" if name == "MITNC-1.0" else name
            assert metadata["License-Expression"] == identifier
            assert metadata.get_all("License-File") == ["LICENSE"]
            assert archive.read(contents["LICENSE"]) == (project / "LICENSE").read_bytes()
            assert not classifiers


def check_docs(project: Path, environment: dict[str, str]) -> None:
    run("make docs", project, environment)
    results = (project / "site/generated/results/index.html").read_text(encoding="utf-8")
    assert "Baseline " in results and ".png" in results
    index = project / "docs/index.md"
    text = index.read_text(encoding="utf-8")
    index.write_text(text + "\n[broken](missing.md)\n", encoding="utf-8")
    assert "missing.md" in run("make docs", project, environment, fails=True)
    index.write_text(text, encoding="utf-8")


def check_dvc(project: Path, environment: dict[str, str], answers: dict[str, str]) -> None:
    output = run("uv run --no-sync dvc repro", project, environment)
    assert "Running stage" not in output
    assert "up to date" in output
    if answers["data_type"] in ("image", "audio"):
        check_changed_files(project, environment)
    (project / "data/raw/extra.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    run("uv run --no-sync dvc add data/raw/extra.csv", project, environment)
    run("git add --all", project, environment)
    tracked = run("git ls-files", project, environment).splitlines()
    assert {"data/raw/extra.csv.dvc", "dvc.lock", "dvc.yaml", ".dvc/config"} <= set(tracked)
    allowed = (".gitkeep", ".gitignore", ".dvc")
    private = [name for name in tracked if name.startswith(("data/", "models/", ".tracking"))]
    assert all(name.endswith(allowed) for name in private)


def check_changed_files(project: Path, environment: dict[str, str]) -> None:
    """Adding, changing or removing a file marks the pipeline as changed, without running it."""
    folder = project / "data/raw/files"
    file = sorted(path for path in folder.rglob("*") if path.is_file())[0]
    content = file.read_bytes()
    extra = folder / "extra.bin"

    def is_changed() -> bool:
        return "data/raw/files" in run("uv run --no-sync dvc status data", project, environment)

    assert not is_changed()
    extra.write_bytes(b"new")
    assert is_changed()
    extra.unlink()
    assert not is_changed()
    file.write_bytes(content + b"changed")
    assert is_changed()
    file.unlink()
    assert is_changed()
    file.write_bytes(content)
    assert not is_changed()


# Each change breaks one rule in the generated code; its guardrail tests must notice.
Leak = tuple[str, str, str]
READS_TEST: Leak = (
    "modeling/train.py",
    "    frame = pd.read_csv(paths.train)\n",
    "    frame = pd.concat([pd.read_csv(paths.train), pd.read_csv(paths.test)])\n",
)
FITS_VALIDATION: Leak = (
    "evaluation.py",
    "score_model(finish_model(fit, train, brief",
    "score_model(finish_model(fit, frame, brief",
)
OUTCOME_IS_FEATURE: Leak = (
    "features.py",
    "if name not in brief.non_feature_columns]",
    "if name not in brief.id_columns]",
)
# The evaluate step fits thresholds again, on the test set.
SETTINGS_FROM_TEST: Leak = (
    "evaluation.py",
    "    model = load_model(paths.model).model\n",
    "    model = load_model(paths.model).model\n"
    "    model = finish_model(lambda _: model.pipeline, test, brief, config)\n",
)
READS_TEST_SAMPLES: Leak = (
    "modeling/train.py",
    "    frame = read_rows(paths.train, paths)\n",
    "    import pandas as pd\n"
    "    frame = pd.concat([read_rows(paths.train, paths), read_rows(paths.test, paths)])\n",
)
CONTENT_IS_NOT_COMPARED: Leak = (
    "evaluation.py",
    'if identical := set(train["content_sha256"]) & set(test["content_sha256"]):',
    "if identical := set():",
)
GROUPS_ARE_NOT_COMPARED: Leak = (
    "evaluation.py",
    "    if brief.group_column and set(train",
    "    if not brief.group_column and set(train",
)
LEAKS: dict[tuple[str, str], dict[str, Leak]] = {
    ("tabular", "classification"): {
        "test rows in training data": (
            "evaluation.py",
            "    check_no_leakage(train, test, brief)\n    check_class_sizes(train",
            "    check_no_leakage(train, test, brief)\n    train = frame\n    check_class_sizes(train",
        ),
        "time split ignores time": (
            "evaluation.py",
            "        for past, future in TimeSeriesSplit(folds).split(moments)",
            "        for future, past in TimeSeriesSplit(folds).split(moments)",
        ),
        "groups are split": (
            "evaluation.py",
            '    if strategy == "group":\n        splitter =',
            '    if strategy == "group":\n        return positions[::2], positions[1::2]\n        splitter =',
        ),
        "leakage check does nothing": (
            "evaluation.py",
            '        raise LeakageError(f"{len(shared)} row IDs',
            '        print(f"{len(shared)} row IDs',
        ),
        "validation rows in cross-validation fit": (
            "evaluation.py",
            "        pipeline = fit(train)\n",
            "        pipeline = fit(frame)\n",
        ),
        "target used as a feature": OUTCOME_IS_FEATURE,
        "training reads the test set": READS_TEST,
        "threshold chosen on the test set": SETTINGS_FROM_TEST,
    },
    ("audio", "regression"): {
        "validation rows in cross-validation fit": FITS_VALIDATION,
        "training reads the test set": READS_TEST_SAMPLES,
        "same content in two splits": CONTENT_IS_NOT_COMPARED,
    },
    ("tabular", "forecasting"): {
        "feature uses a value from after the origin": (
            "features.py",
            "[origin - WINDOW + 1]",
            "[np.minimum(origin + 2, len(values)) - WINDOW]",
        ),
        "unknown column is read from the future": (
            "features.py",
            "        if name in brief.known_in_advance:\n",
            "        if name:\n",
        ),
        "series have different cutoffs": (
            "evaluation.py",
            "    train = frame[times <= cutoff]\n",
            "    first = series_names(frame, brief) == series_names(frame, brief).iloc[0]\n"
            "    train = frame[times <= cutoff + pd.Timedelta(days=2) * first]\n",
        ),
        "leakage check does nothing": (
            "evaluation.py",
            '        raise LeakageError("training data has values',
            '        print("training data has values',
        ),
        "scale of the metric uses the test set": SETTINGS_FROM_TEST,
        "validation rows in backtesting fit": FITS_VALIDATION,
        "training reads the test set": READS_TEST,
    },
    ("image", "anomaly_detection"): {
        "score direction reversed": (
            "evaluation.py",
            "    return -np.asarray(pipeline.score_samples",
            "    return np.asarray(pipeline.score_samples",
        ),
        "threshold chosen on the test set": SETTINGS_FROM_TEST,
        "validation rows in cross-validation fit": FITS_VALIDATION,
        "training reads the test set": READS_TEST_SAMPLES,
        "same group in two splits": GROUPS_ARE_NOT_COMPARED,
    },
    ("text", "clustering"): {
        "vocabulary built from test data": (
            "features.py",
            "    write_rows(train, paths.train, paths)\n",
            "    write_rows(pd.concat([train, test]), paths.train, paths)\n",
        ),
        "validation rows in cross-validation fit": FITS_VALIDATION,
        "training reads the test set": READS_TEST_SAMPLES,
        "same content in two splits": CONTENT_IS_NOT_COMPARED,
        "same group in two splits": GROUPS_ARE_NOT_COMPARED,
    },
}


def check_guardrails(project: Path, environment: dict[str, str], leaks: dict[str, Leak]) -> None:
    """Break one rule at a time in a copy of the project; its guardrail tests must notice."""
    python = project / ".venv" / "bin" / "python"
    large = shutil.ignore_patterns(".venv", ".git", ".dvc", ".tracking", "data", "models", "site")

    def check(leak: str) -> str:
        # `python -m` imports the package from the copy, not from the original project.
        copy = project.parent / f"copy-{leak}".replace(" ", "-")
        shutil.copytree(project, copy, ignore=large)
        file, original, replacement = leaks[leak]
        path = copy / "test_project" / file
        text = path.read_text(encoding="utf-8")
        assert text.count(original) == 1, leak
        path.write_text(text.replace(original, replacement), encoding="utf-8")
        command = f"{python} -m pytest -x tests/test_guardrails.py"
        return run(command, copy, environment, fails=True)

    # The unchanged project has just passed the same tests in `make check`.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for leak, output in zip(leaks, pool.map(check, leaks), strict=True):
            assert "FAILED" in output or "ERROR" in output, leak


def check_example_briefs(project: Path, environment: dict[str, str]) -> None:
    """The briefs on the site are valid and contain no demo values."""
    python = project / ".venv" / "bin" / "python"
    for folder in sorted(path for path in (TEMPLATE / "examples").iterdir() if path.is_dir()):
        answers = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
        example = generate_project(project.parent / "examples", **answers)
        shutil.copyfile(folder / "project_brief.yaml", example / "project_brief.yaml")
        [package] = [path.parent.name for path in example.glob("*/__init__.py")]
        output = run(f"{python} -m {package}.brief", example, environment)
        assert "is valid (status: ready)" in output


@pytest.mark.focused
def test_docs_need_only_their_own_dependencies(tmp_path: Path) -> None:
    holder = 'Peña, "Núñez" & O\'Neil <b>'
    project = generate_project(
        tmp_path,
        framework="pytorch",
        license="MIT",
        copyright_holder=holder,
        copyright_year="2025",
    )
    environment = clean_environment(tmp_path)
    run("uv sync --only-group docs", project, environment)
    installed = run("uv pip list", project, environment)
    assert not [name for name in ("torch", "pandas", "mlflow", "pydantic") if name in installed]
    run("make docs", project, environment | NO_NETWORK)
    api = (project / "site/api/index.html").read_text(encoding="utf-8")
    assert "TabularEstimator" in api and "check_no_leakage" in api
    assert "O'Neil <b>" not in api
    assert f"Copyright (c) 2025 {holder} | MIT License" in html.unescape(api)


@pytest.mark.focused
def test_nested_in_another_git_repository(tmp_path: Path) -> None:
    environment = clean_environment(tmp_path)
    run("git init --quiet", tmp_path, environment)
    project = generate_project(tmp_path, docs="none")
    run("make setup", project, environment)
    assert not (project / ".git").exists()
    run("make data", project, environment | NO_NETWORK)


@pytest.mark.focused
def test_text_networks_without_training(tmp_path: Path) -> None:
    """No full test covers networks for text; this one checks types, inputs and pretrained mode."""
    options = {"data_type": "text", "framework": "pytorch", "docs": "none"}
    project = generate_project(tmp_path, **options, data_versioning="none")
    environment = clean_environment(tmp_path)
    run("make setup", project, environment)
    run("make typecheck", project, environment | NO_NETWORK)
    names = " ".join(f"tests/test_{name}.py" for name in ("dataset", "encoder", "pretrained"))
    run(f"uv run --no-sync pytest {names}", project, environment | NO_NETWORK)
    refused = run("make fetch-model", project, environment | NO_NETWORK, fails=True)
    assert "set model.pretrained.model_id" in refused
