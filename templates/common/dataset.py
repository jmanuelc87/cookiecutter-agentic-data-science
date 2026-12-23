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


class SchemaError(ValueError):
    """The data does not match the expected schema."""


@dataclass(frozen=True)
class Column:
    """Expected properties of one raw column.

    Attributes:
        kind: `number` for numeric columns, `text` for everything else.
        nullable: Whether missing values are allowed.
        minimum: Smallest allowed number.
        maximum: Largest allowed number.
        allowed: Complete set of allowed values.
    """

    kind: Literal["number", "text"]
    nullable: bool = False
    minimum: float | None = None
    maximum: float | None = None
    allowed: tuple[str | int, ...] | None = None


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


def validate_schema(
    frame: pd.DataFrame, brief: Brief, *, for_prediction: bool = False
) -> pd.DataFrame:
    """Check raw data against `SCHEMA` and the project brief.

    Error messages contain column names and counts, never data values.

    Args:
        frame: Raw data.
        brief: Project brief.
{% if task == "forecasting" %}
        for_prediction: The rows are the history to forecast from. Rows after the last known
            target hold only the columns that are known in advance.
{% elif task == "clustering" %}
        for_prediction: Allow the columns that are unknown at prediction time to be missing.
{% else %}
        for_prediction: Allow the {{ "label" if task == "anomaly_detection" else "target" }} and the columns that are unknown at
            prediction time to be missing.
{% endif %}

    Returns:
        The data without columns that are not available at prediction time.
    """
{% if task in ["forecasting", "clustering"] %}
    late = set(brief.unavailable_at_prediction)
{% else %}
    late = {*brief.outcome_columns, *brief.unavailable_at_prediction}
{% endif %}
    undeclared = {*brief.non_feature_columns} - set(SCHEMA)
    if undeclared:
        raise SchemaError(f"columns named in project_brief.yaml but not in SCHEMA: {undeclared}")
    required = [name for name in SCHEMA if not (for_prediction and name in late)]
    problems = []
    if missing := [name for name in required if name not in frame]:
        problems.append(f"missing columns: {missing}")
    if unexpected := [name for name in frame if name not in SCHEMA]:
        problems.append(f"unexpected columns: {unexpected}")
    if frame.empty:
        problems.append("the data has no rows")
{% if task == "forecasting" %}
    past = frame
    if not missing and for_prediction:
        past = frame[~is_future(frame, brief)]
    for name in required:
        if name in frame:
            # Future rows need only what the brief lists as known in advance.
            in_future = name in {*brief.id_columns, *brief.known_in_advance}
            rows = frame if in_future else past
            problems.extend(_column_problems(rows[name], SCHEMA[name]))
{% else %}
    for name in required:
        if name in frame:
            problems.extend(_column_problems(frame[name], SCHEMA[name]))
{% endif %}
    if not missing and frame.duplicated(brief.id_columns).any():
        problems.append(f"duplicate row IDs in {brief.id_columns}")
{% if task != "clustering" %}
    if not problems:
        problems.extend(_{{ {"forecasting": "time", "anomaly_detection": "label"}.get(task, "target") }}_problems(frame, brief{% if task == "forecasting" %}, for_prediction=for_prediction{% endif %}))
{% endif %}
    if problems:
        raise SchemaError("; ".join(problems))
    dropped = late if for_prediction else set(brief.unavailable_at_prediction)
    return frame.drop(columns=[name for name in frame if name in dropped])


def _column_problems(values: pd.Series, column: Column) -> list[str]:
    name = values.name
    present = values.dropna()
    problems = []
    if not column.nullable and len(present) < len(values):
        problems.append(f"{name} has {len(values) - len(present)} missing values")
    if column.kind == "number" and not present.empty:
        if not pd.api.types.is_numeric_dtype(present):
            return [*problems, f"{name} is not numeric"]
        if column.minimum is not None and (present < column.minimum).any():
            problems.append(f"{name} has values below {column.minimum}")
        if column.maximum is not None and (present > column.maximum).any():
            problems.append(f"{name} has values above {column.maximum}")
    if column.allowed is not None and not present.isin(column.allowed).all():
        problems.append(f"{name} has values outside the allowed set")
    return problems


{% if task != "clustering" %}
{% include "tasks/" ~ task ~ "/data_problems.py" %}


{% endif %}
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
