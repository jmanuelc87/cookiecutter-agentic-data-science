{% set task = cookiecutter.task %}
"""Data loading, schema checks and the synthetic dataset."""

import argparse
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .brief import Brief, load_brief
from .config import Paths, load_training_config, setup_logging

logger = logging.getLogger(__name__)

{% if task != "forecasting" %}
DEMO_ROWS = {{ {"anomaly_detection": 2000, "clustering": 800}.get(task, 600) }}
{% endif %}
DEMO_SEED = 7


{% include "common/schema_column.py" %}


{% include "tasks/" ~ task ~ "/synthetic.py" %}


def read_raw(path: Path) -> pd.DataFrame:
    """Read raw data without changing the file.

    Args:
        path: Raw data file.

    Returns:
        The raw data.
    """
    # AGENT:EXTEND data-loading
    # Read other formats or join several files here. Never write to data/raw.
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Check the data section of configs/training.yaml."
        )
    return pd.read_csv(path)


{% include "common/schema_checks.py" %}
def hash_data(path: Path) -> str:
    """Compute a SHA-256 hash of a file, or of every file in a folder.

    Args:
        path: File or folder.

    Returns:
        Hexadecimal digest.
    """
    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for file in files:
        if path.is_dir():
            digest.update(file.relative_to(path).as_posix().encode())
        with file.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
    return digest.hexdigest()


{% if task != "forecasting" %}
def make_scoring_data(brief: Brief) -> pd.DataFrame:
    """Create a small synthetic batch of new rows to predict.

    Args:
        brief: Project brief.

    Returns:
        Raw rows without the columns that are unknown at prediction time.
    """
    late = [*brief.outcome_columns, *brief.unavailable_at_prediction]
    return make_synthetic_data(n_rows=20, seed=DEMO_SEED + 1).drop(columns=late)


{% endif %}
def write_demo_data(paths: Paths) -> None:
    """Write the synthetic training data and a separate file for the predict step.

    Args:
        paths: Project paths.
    """
    raw = paths.root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    make_scoring_data(load_brief(paths)).to_csv(raw / "demo_scoring.csv", index=False)
    make_synthetic_data().to_csv(raw / "demo.csv", index=False)
    logger.info("wrote synthetic demo data to data/raw")


def run(paths: Paths) -> None:
    """Validate the raw data and write the interim dataset.

    Args:
        paths: Project paths.
    """
    brief = load_brief(paths)
    raw_path = load_training_config(paths).data.raw_path
    if brief.status == "ready" and Path(raw_path).name.startswith("demo"):
        raise SchemaError(
            "project_brief.yaml is ready but data.raw_path in configs/training.yaml "
            "still points to the synthetic demo data"
        )
    frame = validate_schema(read_raw(paths.root / raw_path), brief)
    paths.dataset.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(paths.dataset, index=False)
    logger.info("validated %d rows", len(frame))


def main() -> None:
    """Run the `demo` or `validate` command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["demo", "validate"])
    setup_logging()
    if parser.parse_args().command == "demo":
        write_demo_data(Paths())
    else:
        run(Paths())


if __name__ == "__main__":
    main()
