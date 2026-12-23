"""Slow checks: install generated projects and run their Make commands."""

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
    LICENSES,
    NO_NETWORK,
    OPTIONS,
    TEMPLATE,
    clean_environment,
    combination_id,
    full_combinations,
    generate_project,
    run,
)

FULL = full_combinations()
PYTHON_VERSIONS = json.loads((TEMPLATE / "cookiecutter.json").read_text("utf-8"))["python_version"]


# The demo IDs, followed by the outputs of each task.
PREDICTION_COLUMNS = {
    "classification": "demo_customer_id,prediction,probability_0,probability_1",
    "regression": "demo_customer_id,prediction",
    "forecasting": "demo_store,origin,demo_date,step,prediction",
    "anomaly_detection": "demo_payment_id,score,alert",
    "clustering": "demo_customer_id,group,distance",
}


def test_full_combinations_are_balanced() -> None:
    assert len(FULL) == 9
    pairs = {(answers["task"], answers["framework"]) for answers in FULL}
    assert pairs == {(answers["task"], answers["framework"]) for answers in COMBINATIONS}
    for framework in OPTIONS["framework"]:
        chosen = [answers for answers in FULL if answers["framework"] == framework]
        assert len({(answers["tracking"], answers["data_versioning"]) for answers in chosen}) == 4
        assert {answers["docs"] for answers in chosen} == {"mkdocs", "none"}
    for name in LICENSES:
        chosen = [answers for answers in FULL if answers["license"] == name]
        assert {answers["framework"] for answers in chosen} == {"sklearn", "pytorch"}
        assert {answers["docs"] for answers in chosen} == {"mkdocs", "none"}
    assert [answers["docs"] for answers in FULL].count("mkdocs") == 5
    # Every task has a documentation site in one of its projects.
    assert {a["task"] for a in FULL if a["docs"] == "mkdocs"} == set(OPTIONS["task"])
    assert all(answers in COMBINATIONS for answers in FULL)


@pytest.mark.full
@pytest.mark.parametrize("answers", FULL, ids=combination_id)
def test_project_works_before_customization(answers: dict[str, str], tmp_path: Path) -> None:
    # The folder is outside any Git repository.
    # Spread the supported Python versions over the nine projects.
    version = PYTHON_VERSIONS[FULL.index(answers) % len(PYTHON_VERSIONS)]
    project = generate_project(tmp_path, python_version=version, **answers)
    home = tmp_path / "home"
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
    record = json.loads((project / "reports/run.json").read_text(encoding="utf-8"))
    assert record["result"]["meets_minimum"] and record["result"]["beats_baselines"]
    assert record["task"] == answers["task"]
    assert record["git"]["commit"] is None
    run("make predict", project, environment)
    predictions = (project / "data/processed/predictions.csv").read_text(encoding="utf-8")
    assert predictions.splitlines()[0] == PREDICTION_COLUMNS[answers["task"]]

    if answers["docs"] == "mkdocs":
        check_docs(project, environment)
    if answers["data_versioning"] == "dvc":
        check_dvc(project, environment)
    else:
        assert "Nothing to be done" in run("make pipeline", project, environment)
    if answers["tracking"] == "wandb":
        assert "needs online mode" in run("make promote", project, environment, fails=True)
    else:
        assert "needs a person" in run("make promote", project, environment, fails=True)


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


def check_dvc(project: Path, environment: dict[str, str]) -> None:
    output = run("uv run --no-sync dvc repro", project, environment)
    assert "Running stage" not in output
    assert "up to date" in output
    (project / "data/raw/extra.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    run("uv run --no-sync dvc add data/raw/extra.csv", project, environment)
    run("git add --all", project, environment)
    tracked = run("git ls-files", project, environment).splitlines()
    assert {"data/raw/extra.csv.dvc", "dvc.lock", "dvc.yaml", ".dvc/config"} <= set(tracked)
    allowed = (".gitkeep", ".gitignore", ".dvc")
    private = [name for name in tracked if name.startswith(("data/", "models/", ".tracking"))]
    assert all(name.endswith(allowed) for name in private)


@pytest.mark.full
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
LEAKS: dict[str, dict[str, Leak]] = {
    "classification": {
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
    "regression": {
        "validation rows in cross-validation fit": FITS_VALIDATION,
        "target used as a feature": OUTCOME_IS_FEATURE,
        "training reads the test set": READS_TEST,
    },
    "forecasting": {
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
    "anomaly_detection": {
        "label used as a feature": OUTCOME_IS_FEATURE,
        "score direction reversed": (
            "evaluation.py",
            "    return -np.asarray(pipeline.score_samples",
            "    return np.asarray(pipeline.score_samples",
        ),
        "threshold chosen on the test set": SETTINGS_FROM_TEST,
        "validation rows in cross-validation fit": FITS_VALIDATION,
        "training reads the test set": READS_TEST,
    },
    "clustering": {
        "test set influences the number of groups": (
            "features.py",
            "    train.to_csv(paths.train, index=False)\n",
            "    pd.concat([train, test]).to_csv(paths.train, index=False)\n",
        ),
        "ID used as a feature": (
            "features.py",
            "    if excluded := sorted(brief.non_feature_columns & set(brief.features)):\n",
            "    if excluded := []:\n",
        ),
        "validation rows in cross-validation fit": FITS_VALIDATION,
        "training reads the test set": READS_TEST,
    },
}


@pytest.mark.full
@pytest.mark.parametrize("task", LEAKS)
def test_guardrails_notice_leakage(task: str, tmp_path: Path) -> None:
    leaks = LEAKS[task]
    project = generate_project(tmp_path, task=task, data_versioning="none", docs="none")
    environment = clean_environment(tmp_path)
    run("make setup", project, environment)
    python = project / ".venv" / "bin" / "python"

    def check(leak: str | None) -> str:
        # `python -m` imports the package from the copy, not from the original project.
        copy = tmp_path / f"copy-{leak or 'unchanged'}".replace(" ", "-")
        shutil.copytree(project, copy, ignore=shutil.ignore_patterns(".venv"))
        if leak:
            file, original, replacement = leaks[leak]
            path = copy / "test_project" / file
            text = path.read_text(encoding="utf-8")
            assert text.count(original) == 1, leak
            path.write_text(text.replace(original, replacement), encoding="utf-8")
        command = f"{python} -m pytest tests/test_guardrails.py"
        return run(command, copy, environment, fails=leak is not None)

    assert "passed" in check(None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for leak, output in zip(leaks, pool.map(check, leaks), strict=True):
            assert "FAILED" in output or "ERROR" in output, leak


@pytest.mark.full
def test_nested_in_another_git_repository(tmp_path: Path) -> None:
    environment = clean_environment(tmp_path)
    run("git init --quiet", tmp_path, environment)
    project = generate_project(tmp_path, docs="none")
    run("make setup", project, environment)
    assert not (project / ".git").exists()
    run("make data", project, environment | NO_NETWORK)
