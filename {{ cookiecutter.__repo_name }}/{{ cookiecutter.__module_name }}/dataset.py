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

DEMO_ROWS = 600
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


# AGENT:EXTEND data-schema
# Describe every raw column. Keep make_synthetic_data in line with this schema.
SCHEMA: dict[str, Column] = {
    "demo_customer_id": Column("text"),
    "region": Column("text", allowed=("north", "south", "east", "west")),
    "plan": Column("text", allowed=("basic", "plus", "premium")),
    "tenure_months": Column("number", minimum=0),
    "monthly_spend": Column("number", nullable=True, minimum=0),
    "support_tickets": Column("number", minimum=0),
{% if cookiecutter.task == "classification" %}
    "demo_cancel_reason": Column("text", nullable=True),
    "demo_churned": Column("number", allowed=(0, 1)),
{% else %}
    "demo_next_month_items": Column("number", minimum=0),
    "demo_next_month_spend": Column("number", minimum=0),
{% endif %}
}


def make_synthetic_data(n_rows: int = DEMO_ROWS, seed: int = DEMO_SEED) -> pd.DataFrame:
    """Create a seeded synthetic dataset that matches `SCHEMA`.

    The tests always use this function, so they never need real data.

    Args:
        n_rows: Number of rows.
        seed: Random seed.

    Returns:
        Synthetic raw data.
    """
    rng = np.random.default_rng(seed)
    plan = rng.choice(["basic", "plus", "premium"], size=n_rows, p=[0.5, 0.3, 0.2])
    tenure = rng.integers(0, 72, size=n_rows)
    tickets = rng.poisson(1.5, size=n_rows)
    base_spend = pd.Series(plan).map({"basic": 20.0, "plus": 45.0, "premium": 80.0}).to_numpy()
    spend = np.round(np.clip(base_spend + rng.normal(0, 8, size=n_rows), 5, None), 2)
{% if cookiecutter.task == "classification" %}
    signal = 0.9 * tickets - 0.05 * tenure - 0.02 * spend + 0.6
    churned = (rng.random(n_rows) < 1 / (1 + np.exp(-signal))).astype(int)
    reason = pd.Series(rng.choice(["price", "service"], size=n_rows)).where(churned == 1)
{% else %}
    expected = 1.1 * spend - 3 * tickets + 0.2 * tenure + 10
    next_spend = np.round(np.clip(expected + rng.normal(0, 8, size=n_rows), 0, None), 2)
{% endif %}
    return pd.DataFrame(
        {
            "demo_customer_id": [f"C{seed:03d}-{i:05d}" for i in range(n_rows)],
            "region": rng.choice(["north", "south", "east", "west"], size=n_rows),
            "plan": plan,
            "tenure_months": tenure,
            "monthly_spend": np.where(rng.random(n_rows) < 0.05, np.nan, spend),
            "support_tickets": tickets,
{% if cookiecutter.task == "classification" %}
            "demo_cancel_reason": reason,
            "demo_churned": churned,
{% else %}
            "demo_next_month_items": np.ceil(next_spend / 10).astype(int),
            "demo_next_month_spend": next_spend,
{% endif %}
        }
    )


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
        for_prediction: Allow the target and the columns that are unknown at
            prediction time to be missing.

    Returns:
        The data without columns that are not available at prediction time.
    """
    late = {brief.target_column, *brief.unavailable_at_prediction}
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
    for name in required:
        if name in frame:
            problems.extend(_column_problems(frame[name], SCHEMA[name]))
    if not missing and frame.duplicated(brief.id_columns).any():
        problems.append(f"duplicate row IDs in {brief.id_columns}")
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


def write_demo_data(paths: Paths) -> None:
    """Write the synthetic training data and a separate unlabeled scoring batch.

    Args:
        paths: Project paths.
    """
    brief = load_brief(paths)
    raw = paths.root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    late = [brief.target_column, *brief.unavailable_at_prediction]
    scoring = make_synthetic_data(n_rows=20, seed=DEMO_SEED + 1).drop(columns=late)
    scoring.to_csv(raw / "demo_scoring.csv", index=False)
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
