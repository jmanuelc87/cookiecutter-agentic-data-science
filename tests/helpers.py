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

DATA_TYPES = ["tabular", "image", "text", "audio"]
TASKS = ["classification", "regression", "forecasting", "anomaly_detection", "clustering"]
FRAMEWORKS = ["sklearn", "pytorch"]
LICENSES = ["none", "MIT", "Apache-2.0", "MITNC-1.0"]
RESOURCES = ["text", "image", "audio"]
# The pairs of the task r2r that can start from a pretrained model.
PRETRAINED_PAIRS = {("text", "text"), ("image", "text"), ("audio", "text"), ("text", "image")}


def is_valid(data_type: str, task: str, framework: str) -> bool:
    """Tell whether the template offers a combination; written independently of the wrapper."""
    if data_type == "tabular":
        return (task, framework) != ("clustering", "pytorch")
    return task != "forecasting" and (data_type == "text" or framework == "pytorch")


def rotated(position: int) -> dict[str, str]:
    """Rotate the other options, so that every value and every pair of tools appears often."""
    return {
        "tracking": ("mlflow", "wandb")[position % 2],
        "data_versioning": ("dvc", "none")[position // 2 % 2],
        "docs": ("mkdocs", "none")[position // 4 % 2],
        "license": LICENSES[(position + position // 4) % 4],
    }


COMBINATIONS = [
    {"data_type": data_type, "task": task, "framework": framework, **rotated(position)}
    for position, (data_type, task, framework) in enumerate(
        values for values in itertools.product(DATA_TYPES, TASKS, FRAMEWORKS) if is_valid(*values)
    )
]

# The only projects that are installed and trained: one for each task except r2r.
OPTION_NAMES = ["task", "data_type", "framework", "tracking", "data_versioning", "docs", "license"]
FULL = [
    dict(zip(OPTION_NAMES, values, strict=True))
    for values in (
        ("classification", "tabular", "sklearn", "mlflow", "dvc", "mkdocs", "none"),
        ("regression", "audio", "pytorch", "wandb", "none", "none", "Apache-2.0"),
        ("forecasting", "tabular", "sklearn", "wandb", "dvc", "mkdocs", "MIT"),
        ("anomaly_detection", "image", "pytorch", "mlflow", "dvc", "none", "MITNC-1.0"),
        ("clustering", "text", "sklearn", "mlflow", "none", "mkdocs", "MIT"),
    )
]

# The trained r2r projects use every encoder and every decoder once.
R2R_NAMES = ["input_resource", "output_resource", *OPTION_NAMES[3:]]
R2R_FULL = [
    {"task": "r2r", "framework": "pytorch", **dict(zip(R2R_NAMES, values, strict=True))}
    for values in (
        ("text", "image", "mlflow", "dvc", "mkdocs", "none"),
        ("image", "audio", "wandb", "none", "none", "Apache-2.0"),
        ("audio", "text", "wandb", "dvc", "none", "MIT"),
    )
]
R2R_COMBINATIONS = R2R_FULL + [
    {
        "task": "r2r",
        "framework": "pytorch",
        "input_resource": first,
        "output_resource": second,
        **rotated(position),
    }
    for position, (first, second) in enumerate(itertools.product(RESOURCES, repeat=2))
    if (first, second)
    not in {(answers["input_resource"], answers["output_resource"]) for answers in R2R_FULL}
]


def combination_id(answers: dict[str, str]) -> str:
    """Name a combination, for example `text-clustering-sklearn-mlflow-dvc-mkdocs-MIT`."""
    return "-".join(f"no_{name}" if value == "none" else value for name, value in answers.items())


def generate_project(output_dir: Path, **answers: Any) -> Path:
    """Generate a project in this process, with the same code as the wrapper."""
    answers = {"project_name": "Test Project", "author_name": "Test Team", **answers}
    resolved = generate.complete_answers(answers)
    generate.check_names(resolved)
    generate.check_combination(resolved)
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
    print(f"$ {command}\n{result.stdout}")  # for the log of `scripts/run_tests.py`
    assert (result.returncode != 0) == fails, f"{command}\n{result.stdout[-6000:]}"
    return result.stdout
