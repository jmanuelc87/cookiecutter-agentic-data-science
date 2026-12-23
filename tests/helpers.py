"""Generate projects and run commands in them."""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

TEMPLATE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEMPLATE / "scripts"))

import generate  # noqa: E402

OPTIONS = {
    "task": ["classification", "regression", "forecasting", "anomaly_detection", "clustering"],
    "framework": ["sklearn", "pytorch"],
    "tracking": ["mlflow", "wandb"],
    "data_versioning": ["dvc", "none"],
    "docs": ["mkdocs", "none"],
}
LICENSES = ["none", "MIT", "Apache-2.0", "MITNC-1.0"]


def is_valid(answers: dict[str, str]) -> bool:
    """Clustering is only available with scikit-learn."""
    return (answers["task"], answers["framework"]) != ("clustering", "pytorch")


def add_license(answers: dict[str, str]) -> dict[str, str]:
    """Rotate the licenses: each one meets every task, framework and docs value."""
    versioning = OPTIONS["data_versioning"].index(answers["data_versioning"])
    tracking = OPTIONS["tracking"].index(answers["tracking"])
    return {**answers, "license": LICENSES[2 * versioning + tracking]}


COMBINATIONS = [
    add_license(answers)
    for values in itertools.product(*OPTIONS.values())
    if is_valid(answers := dict(zip(OPTIONS, values, strict=True)))
]


def full_combinations() -> list[dict[str, str]]:
    """Choose one project for each valid task and framework.

    Each framework meets all four pairs of tracking and data versioning. The two frameworks of a task
    have different pairs, and one of them has a documentation site.
    """
    result = []
    for framework, name in enumerate(OPTIONS["framework"]):
        for task, task_name in enumerate(OPTIONS["task"]):
            pair = 3 - task if framework else task % 4
            chosen = {
                "task": task_name,
                "framework": name,
                "tracking": OPTIONS["tracking"][pair // 2],
                "data_versioning": OPTIONS["data_versioning"][pair % 2],
                "docs": OPTIONS["docs"][framework ^ (task in (1, 2))],
            }
            if is_valid(chosen):
                result.append(add_license(chosen))
    return result


def combination_id(answers: dict[str, str]) -> str:
    """Name a combination, for example `classification-sklearn-mlflow-dvc-mkdocs-MIT`."""
    return "-".join(f"no_{name}" if value == "none" else value for name, value in answers.items())


def generate_project(output_dir: Path, **answers: Any) -> Path:
    """Generate a project in this process, with the same code as the wrapper."""
    answers = {"project_name": "Test Project", "author_name": "Test Team", **answers}
    resolved = generate.complete_answers(answers)
    generate.check_names(resolved)
    generate.check_framework(resolved)
    generate.check_copyright(resolved)
    return generate.generate(answers, resolved, output_dir)


def run_wrapper(answers: Any, folder: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """Run the wrapper as an agent does. `answers` can also be raw text."""
    file = folder / "answers.json"
    file.write_text(answers if isinstance(answers, str) else json.dumps(answers), encoding="utf-8")
    command = [sys.executable, str(TEMPLATE / "scripts" / "generate.py"), "--answers", str(file)]
    return subprocess.run(
        [*command, "--output-dir", str(folder / "out"), *options],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )


def clean_environment(home: Path) -> dict[str, str]:
    """Build an environment without accounts, credentials or personal settings."""
    prefixes = ("VIRTUAL_ENV", "UV_", "WANDB_", "MLFLOW_", "GIT_", "PYTEST_", "MAKE")
    environment = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}

    def uv(*arguments: str) -> str:
        return subprocess.run(
            ["uv", *arguments], capture_output=True, text=True, check=True
        ).stdout.strip()

    return environment | {
        "HOME": str(home),
        "UV_CACHE_DIR": uv("cache", "dir"),
        "UV_PYTHON_INSTALL_DIR": uv("python", "dir"),
        "OMP_NUM_THREADS": "2",
    }


# After setup, every connection to another machine must fail.
NO_NETWORK = {
    name: "http://127.0.0.1:9"
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
} | {"NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1", "UV_OFFLINE": "1"}


def run(command: str, project: Path, environment: dict[str, str], *, fails: bool = False) -> str:
    """Run a command, check whether it succeeds, and return all its output."""
    result = subprocess.run(
        command.split(),
        cwd=project,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=900,
        check=False,
    )
    assert (result.returncode != 0) == fails, f"{command}\n{result.stdout[-6000:]}"
    return result.stdout
