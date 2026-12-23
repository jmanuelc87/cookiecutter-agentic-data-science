"""Full tests: install and train one project for each task, three for r2r, and nothing else.

The focused tests at the end install a project but never train a model.
"""

import email
import html
import json
import re
import shutil
import time
import tomllib
import zipfile
from collections.abc import Callable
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
    R2R_COMBINATIONS,
    R2R_FULL,
    RESOURCES,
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
# Smallest share of outputs in which the reader must recognize the right concept. With the inputs of
# other pairs, it must stay below a quarter; guessing gives about 8%.
READER_TARGETS = {"text": 0.7, "audio": 0.7, "image": 0.5}
WRONG_INPUT_LIMIT = 0.25

# Receives the name of a score, its value and its target.
SaveScore = Callable[[str, float, str], None]


def print_score(name: str, value: float, target: str) -> None:
    print(f"{name}: {value:.3f} (target: {target})")


@pytest.fixture
def save_score(record_property: Callable[[str, object], None]) -> SaveScore:
    """Add scores to the report of pytest, where `scripts/run_tests.py` finds them."""

    def save(name: str, value: float, target: str) -> None:
        print_score(name, value, target)
        record_property(f"score:{name}", json.dumps({"value": value, "target": target}))

    return save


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
    for side in ("input_resource", "output_resource"):
        assert sorted(answers[side] for answers in R2R_FULL) == sorted(RESOURCES)


@pytest.mark.full
@pytest.mark.parametrize("answers", FULL, ids=combination_id)
def test_project_works_before_customization(
    answers: dict[str, str], tmp_path: Path, save_score: SaveScore
) -> None:
    # Spread the supported Python versions over the projects.
    version = PYTHON_VERSIONS[FULL.index(answers) % len(PYTHON_VERSIONS)]
    check_project(answers | {"python_version": version}, tmp_path, save_score)


@pytest.mark.full
@pytest.mark.parametrize("answers", R2R_FULL, ids=combination_id)
def test_r2r_project_works_before_customization(
    answers: dict[str, str], tmp_path: Path, save_score: SaveScore
) -> None:
    version = PYTHON_VERSIONS[R2R_FULL.index(answers) % len(PYTHON_VERSIONS)]
    check_project(answers | {"python_version": version}, tmp_path, save_score)


def check_project(
    answers: dict[str, str], folder: Path, save_score: SaveScore = print_score
) -> None:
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
    is_r2r = answers["task"] == "r2r"
    if is_r2r:
        # The same processor everywhere gives comparable results.
        settings = project / "configs/training.yaml"
        text = settings.read_text(encoding="utf-8")
        assert text.count("\ndevice: auto\n") == 1
        settings.write_text(text.replace("\ndevice: auto\n", "\ndevice: cpu\n"), encoding="utf-8")
    run("make check", project, environment)
    if answers["docs"] == "mkdocs":
        run("make docs", project, environment)
        assert "no results yet" in (project / "site/generated/results/index.html").read_text()

    start = time.monotonic()
    run("make pipeline", project, environment)
    minutes = (time.monotonic() - start) / 60
    if is_r2r:
        check_r2r_results(project, answers, minutes, save_score)
        check_r2r_people_only(project, environment, answers)
    else:
        check_results(project, answers, save_score)
    run("make predict", project, environment)
    if is_r2r:
        check_generated_files(project, answers)
    else:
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
    if leaks := R2R_LEAKS if is_r2r else LEAKS.get((answers["data_type"], answers["task"])):
        check_guardrails(project, environment, leaks)
    if answers.get("data_type") == "tabular" and answers["task"] == "classification":
        check_example_briefs(project, environment)


def check_results(project: Path, answers: dict[str, str], save_score: SaveScore) -> None:
    record = json.loads((project / "reports/run.json").read_text(encoding="utf-8"))
    result, scores = record["result"], record["metrics"]["test"]
    save_score(
        result["primary_metric"], result["score"], f"at least as good as {result['minimum_score']}"
    )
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


def check_r2r_results(
    project: Path, answers: dict[str, str], minutes: float, save_score: SaveScore
) -> None:
    """The reader recognizes most outputs, but not if the model gets the input of another pair."""
    record = json.loads((project / "reports/run.json").read_text(encoding="utf-8"))
    result, scores = record["result"], record["metrics"]["test"]
    found, wrong = (scores[name]["concept_accuracy"] for name in ("model", "wrong_inputs"))
    pair = answers["input_resource"][0].upper() + "2" + answers["output_resource"][0].upper()
    target = READER_TARGETS[answers["output_resource"]]
    save_score("reader", found, f">= {target}")
    save_score("wrong_inputs", wrong, f"< {WRONG_INPUT_LIMIT}")
    # Other computers can be slower, so the time is only reported.
    save_score("pipeline_minutes", round(minutes, 2), "<= 4 on a laptop, not enforced")
    assert record["pair"] == pair and record["device"] == "cpu"
    assert found >= target
    assert wrong < WRONG_INPUT_LIMIT
    assert result["meets_minimum"] and result["uses_input"]
    assert "baseline_nearest_input" in scores
    assert record["checks"]["copying"]["checked"] == record["evaluated_inputs"]


def check_r2r_people_only(
    project: Path, environment: dict[str, str], answers: dict[str, str]
) -> None:
    """An agent can prepare a review, but not score outputs or download a model."""
    assert "A person must run" in run("make review", project, environment)
    assert (project / "reports/review/index.html").exists()
    assert not (project / "reports/review/scores.csv").exists()
    if (project / "test_project/modeling/pretrained.py").exists():
        refused = run("make fetch-model", project, environment, fails=True)
        assert "set model.pretrained.model_id" in refused


def check_generated_files(project: Path, answers: dict[str, str]) -> None:
    folder = project / "data/generated"
    folder /= (folder / "latest.txt").read_text(encoding="utf-8").strip()
    lines = (folder / "manifest.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 13 and all(line.endswith(",true") for line in lines[1:])
    files = 0 if answers["output_resource"] == "text" else 12
    assert len(list(folder.glob("outputs/*"))) == files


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
    if answers["task"] == "r2r":
        for side in ("input", "output"):
            if answers[f"{side}_resource"] != "text":
                check_changed_files(project, environment, f"data/raw/{side}s")
    elif answers["data_type"] in ("image", "audio"):
        check_changed_files(project, environment, "data/raw/files")
    (project / "data/raw/extra.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    run("uv run --no-sync dvc add data/raw/extra.csv", project, environment)
    run("git add --all", project, environment)
    tracked = run("git ls-files", project, environment).splitlines()
    assert {"data/raw/extra.csv.dvc", "dvc.lock", "dvc.yaml", ".dvc/config"} <= set(tracked)
    allowed = (".gitkeep", ".gitignore", ".dvc")
    private = [name for name in tracked if name.startswith(("data/", "models/", ".tracking"))]
    assert all(name.endswith(allowed) for name in private)


def check_changed_files(project: Path, environment: dict[str, str], name: str) -> None:
    """Adding, changing or removing a file marks the pipeline as changed, without running it."""
    folder = project / name
    file = sorted(path for path in folder.rglob("*") if path.is_file())[0]
    content = file.read_bytes()
    extra = folder / "extra.bin"

    def is_changed() -> bool:
        return name in run("uv run --no-sync dvc status data", project, environment)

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

R2R_LEAKS: dict[str, Leak] = {
    "training reads the test set": (
        "modeling/train.py",
        "    samples = choose_samples(\n",
        "    read_rows(paths.test, paths)\n    samples = choose_samples(\n",
    ),
    "same output in two splits": (
        "evaluation.py",
        '    columns = [INPUT_ID, "input_sha256", "output_sha256"]\n',
        '    columns = [INPUT_ID, "input_sha256"]\n',
    ),
    "ignored input is not reported": (
        "evaluation.py",
        '        "uses_input": bool(gain.mean() > 2 * uncertainty and gain.mean() > 0),\n',
        '        "uses_input": True,\n',
    ),
    "copies are not reported": (
        "evaluation.py",
        "        if distance <= limit\n",
        "        if distance < 0\n",
    ),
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


@pytest.mark.focused
def test_all_r2r_pairs_without_full_training(tmp_path: Path) -> None:
    """The tests and the types of all nine pairs, in one environment that has all their packages.

    They calculate a loss and generate an output for each pair, load tiny pretrained models offline, and
    check the rules about splits, generated files, copies, ignored inputs, consent and the review.
    """
    projects = {
        f"{a['input_resource']}-{a['output_resource']}": generate_project(tmp_path / str(i), **a)
        for i, a in enumerate(R2R_COMBINATIONS)
    }
    assert len(projects) == 9
    contents = [
        tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
        for project in projects.values()
    ]
    packages = {name for content in contents for name in content["project"]["dependencies"]}
    tools = {name for content in contents for name in content["dependency-groups"]["dev"]}
    # This project already has every PyTorch package.
    base = projects["image-audio"]
    text = (base / "pyproject.toml").read_text(encoding="utf-8")
    for field, names in (("dependencies", packages), ("dev", tools)):
        text, number = re.subn(
            rf"^{field} = \[.*?^\]$",
            lambda _, field=field, names=names: f"{field} = {json.dumps(sorted(names))}",
            text,
            flags=re.MULTILINE | re.DOTALL,
        )
        assert number == 1, field
    (base / "pyproject.toml").write_text(text, encoding="utf-8")
    environment = clean_environment(tmp_path)
    run("uv sync --quiet", base, environment)
    python = base / ".venv" / "bin" / "python"

    def check(project: Path) -> None:
        run(f"{python} -m mypy test_project tests", project, environment | NO_NETWORK)
        run(f"{python} -m pytest -q tests", project, environment | NO_NETWORK)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(check, projects.values()))
