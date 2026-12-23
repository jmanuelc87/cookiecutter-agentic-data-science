"""Run the full test for one combination: install the project, train it and run every command."""

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import generate
from helpers import DATA_TYPES, FRAMEWORKS, LICENSES, RESOURCES, TASKS
from test_full import PYTHON_VERSIONS, check_project


def main() -> None:
    """Read the options, reject invalid combinations and run the test in a temporary folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    options = {
        "data_type": DATA_TYPES,
        "task": [*TASKS, "r2r"],
        "input_resource": ["none", *RESOURCES],
        "output_resource": ["none", *RESOURCES],
        "framework": FRAMEWORKS,
        "tracking": ["mlflow", "wandb"],
        "data_versioning": ["dvc", "none"],
        "docs": ["mkdocs", "none"],
        "license": LICENSES,
        "python_version": PYTHON_VERSIONS,
    }
    for name, values in options.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}", dest=name, choices=values, default=values[0]
        )
    answers = vars(parser.parse_args())
    if answers["task"] == "r2r":
        answers["data_type"] = "none"
    try:
        generate.check_combination(answers)
    except generate.AnswersError as error:
        raise SystemExit(f"{error}") from None
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        check_project(answers, Path(folder).resolve())
    print(f"passed in {time.monotonic() - start:.0f} seconds")


if __name__ == "__main__":
    main()
