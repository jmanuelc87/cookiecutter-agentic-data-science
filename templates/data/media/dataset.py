{% set task = cookiecutter.task %}
{% set type = cookiecutter.data_type %}
{% set files = type != "text" %}
"""The manifest: loading, checks, the report about the data and the synthetic dataset."""

import argparse
import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import numpy as np
import pandas as pd

from . import samples
from .brief import Brief, load_brief
from .config import Paths, PreprocessingConfig, load_training_config, setup_logging, write_json

logger = logging.getLogger(__name__)

DEMO_ROWS = {{ {"anomaly_detection": 800}.get(task, 600) }}
DEMO_SEED = 7
DEMO_ROWS_PER_GROUP = 4

# The manifest and the files that it lists are next to each other.
FILES = "files"
ID = "sample_id"
# Read as text, so that IDs keep their zeros and texts such as "NA" are not missing values.
TEXT_COLUMNS = (ID, "path", "text", "content_sha256", "fingerprint")
MISSING = ("", "NA", "N/A", "NaN", "nan", "NULL", "null", "None")


{% include "common/schema_column.py" %}


{% include "data/media/synthetic.py" %}


def _names(frame: pd.DataFrame, rows: Any) -> list[str]:
    ids = frame[ID] if ID in frame else pd.Series(frame.index, index=frame.index).astype(str)
    return [str(name) for name in ids[rows]]


def resolve_paths(frame: pd.DataFrame, folder: Path) -> pd.DataFrame:
    """Turn the paths of the manifest into full paths and reject those that lead elsewhere.

    Args:
        frame: Manifest rows with the column `path`, relative to `folder`.
        folder: Folder that must contain every file.

    Returns:
        A copy with full paths. The files do not need to exist.
    """
    root = folder.resolve()

    def is_safe(value: str) -> bool:
        path = PurePosixPath(value)
        if not value.strip() or path.is_absolute() or ".." in path.parts:
            return False
        if "\\" in value or PureWindowsPath(value).drive:
            return False
        # Following links shows whether one of them leads outside the folder.
        return (folder / value).resolve().is_relative_to(root)

    safe = frame["path"].map(is_safe).astype(bool)
    if not safe.all():
        raise SchemaError(
            f"{(~safe).sum()} paths are empty, absolute, contain `..` or lead outside the folder "
            f"{FILES}: samples {_names(frame, ~safe)}"
        )
    return frame.assign(path=[str(folder / value) for value in frame["path"]])


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        names = pd.read_csv(path, nrows=0, encoding="utf-8").columns
        return pd.read_csv(
            path,
            dtype=dict.fromkeys(TEXT_COLUMNS, str),
            keep_default_na=False,
            na_values={name: list(MISSING) for name in names if name not in TEXT_COLUMNS},
            encoding="utf-8",
        )
    except UnicodeDecodeError as error:
        raise SchemaError(f"{path.name} is not UTF-8; convert it before you continue") from error


def read_raw(path: Path) -> pd.DataFrame:
    """Read a manifest without changing it or the files that it lists.

    Args:
        path: Manifest. Its files are in the folder `files` next to it.

    Returns:
        One row for each sample, with full paths.
    """
    # AGENT:EXTEND data-loading
    # Read other kinds of manifests here. Never write to data/raw.
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Check the data section of configs/training.yaml."
        )
    frame = _read_csv(path)
    if ID in frame and (frame[ID].str.strip() == "").any():
        raise SchemaError(f"{ID} has empty values")
    return resolve_paths(frame, path.parent / FILES) if "path" in frame else frame


def read_rows(file: Path, paths: Paths) -> pd.DataFrame:
    """Read rows that an earlier step wrote with `write_rows`.

    Args:
        file: Validated dataset, training rows or test rows.
        paths: Project paths.

    Returns:
        Manifest rows with full paths.
    """
    frame = _read_csv(file)
    return resolve_paths(frame, _files_folder(paths)) if "path" in frame else frame


def write_rows(frame: pd.DataFrame, file: Path, paths: Paths) -> None:
    """Write manifest rows with relative paths, so that they are the same on every machine.

    Args:
        frame: Manifest rows with full paths.
        file: Destination.
        paths: Project paths.
    """
    if "path" in frame:
        folder = _files_folder(paths)
        frame = frame.assign(
            path=[Path(value).relative_to(folder).as_posix() for value in frame["path"]]
        )
    file.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(file, index=False)


def _files_folder(paths: Paths) -> Path:
    return (paths.root / load_training_config(paths).data.raw_path).parent / FILES


{% include "common/schema_checks.py" %}
def inspect_samples(
    frame: pd.DataFrame, settings: PreprocessingConfig, folder: Path | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Open every sample, describe it and collect everything that looks wrong.

    Nothing is deleted or repaired. A person decides what happens to each sample.

    Args:
        frame: Manifest rows with full paths.
        settings: How samples are read.
        folder: Folder whose files must all be in the manifest, or None to skip this check.

    Returns:
        The rows with a content hash, a fingerprint and the description of each sample, and a report
        with counts and sample IDs. Samples under `problems` cannot be used.
    """
    problems: dict[str, list[str]] = defaultdict(list)
    warnings: dict[str, list[str]] = defaultdict(list)
    described: list[dict[str, Any]] = []
    column = samples.content_column(frame)
    for name, value in zip(frame[ID], frame[column], strict=True):
        try:
{% if files %}
            sample = samples.inspect(value, settings)
{% else %}
            sample = samples.inspect(value, settings, from_file=column == "path")
{% endif %}
        except samples.SampleError as error:
            problems[error.kind].append(name)
            described.append({"content_sha256": None, "fingerprint": None})
            continue
        for warning in sample.warnings:
            warnings[warning].append(name)
        described.append(
            {
                "content_sha256": sample.sha256,
                "fingerprint": sample.fingerprint,
                **sample.description,
            }
        )
    table = pd.DataFrame(described, index=frame.index)
    repeated = table["content_sha256"].notna() & table["content_sha256"].duplicated(keep=False)
    warnings["duplicate"] = _names(frame, repeated)
    copies = table.groupby("content_sha256")["content_sha256"].transform("size").fillna(1)
    similar = samples.find_similar(table["fingerprint"], table["fingerprint"])
    warnings["near_duplicate"] = _names(frame, similar > copies.to_numpy())
    report: dict[str, Any] = {
        "samples": len(frame),
        "problems": {kind: _entry(names) for kind, names in sorted(problems.items())},
        "warnings": {kind: _entry(names) for kind, names in sorted(warnings.items()) if names},
        "unlisted_files": len(find_unlisted(frame, folder)) if folder else 0,
        "description": {
            name: {
                "minimum": float(table[name].min()),
                "median": float(table[name].median()),
                "maximum": float(table[name].max()),
            }
            for name in samples.NUMBERS
            if name in table
        },
    }
    return pd.concat([frame, table], axis=1), report


def _entry(names: list[str]) -> dict[str, Any]:
    return {"count": len(names), "sample_ids": names}


def find_unlisted(frame: pd.DataFrame, folder: Path) -> list[str]:
    """Find files that no row of the manifest names. Hidden files are left out.

    Args:
        frame: Manifest rows with full paths.
        folder: Folder with the files.

    Returns:
        Paths relative to the folder.
    """
    listed = set(frame["path"]) if "path" in frame else set()
    found = (path for path in folder.rglob("*") if path.is_file())
    return sorted(
        path.relative_to(folder).as_posix()
        for path in found
        if str(path) not in listed and not path.name.startswith(".")
    )


def fail_on_problems(report: dict[str, Any], hint: str) -> None:
    """Stop if there are samples that cannot be used.

    Args:
        report: Result of `inspect_samples`.
        hint: Where a person finds the details.
    """
    if report["problems"]:
        counts = {kind: entry["count"] for kind, entry in report["problems"].items()}
        raise SchemaError(
            f"some samples cannot be used: {counts}. {hint} Nothing was deleted or repaired"
        )


def read_batch(
    source: Path, brief: Brief, settings: PreprocessingConfig
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read and check new samples for the predict step.

    Args:
        source: Manifest of the new samples.
        brief: Project brief.
        settings: How samples are read.

    Returns:
        The rows and the report about them.
    """
    frame = validate_schema(read_raw(source), brief, for_prediction=True)
    _, report = inspect_samples(frame, settings)
    fail_on_problems(report, f"Samples: {report['problems']}.")
    return frame, report


def hash_data(path: Path) -> str:
    """Compute a SHA-256 hash of a manifest and the content of every file next to it.

    Args:
        path: Manifest.

    Returns:
        Hexadecimal digest.
    """
    digest = hashlib.sha256()
    folder = path.parent / FILES
    files = sorted(file for file in folder.rglob("*") if file.is_file()) if folder.is_dir() else []
    for file in (path, *files):
        name = file.relative_to(path.parent).as_posix()
        with file.open("rb") as stream:
            content = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(f"{name}\0{content}\n".encode())
    return digest.hexdigest()


def make_scoring_data(brief: Brief) -> pd.DataFrame:
    """Create a small synthetic manifest of new samples to predict.

    Args:
        brief: Project brief.

    Returns:
        Manifest rows without the columns that are unknown at prediction time.
    """
    late = [*brief.outcome_columns, *brief.unavailable_at_prediction]
    return make_synthetic_data(n_rows=20, seed=DEMO_SEED + 1).drop(columns=late)


def write_demo_data(paths: Paths) -> None:
    """Write the synthetic training data, and separate samples for the predict step.

    Args:
        paths: Project paths.
    """
    raw = paths.root / "data" / "raw"
    manifest, scoring = raw / "manifest.csv", raw / "scoring" / "manifest.csv"
    names = tuple(f"S{seed:03d}-" for seed in (DEMO_SEED, DEMO_SEED + 1))
    is_real = [
        path
        for path in (manifest, scoring)
        if path.exists() and "demo_group" not in _read_csv(path)
    ]
    for folder in (raw / FILES, scoring.parent / FILES):
        is_real += [
            path
            for path in folder.rglob("*")
            if path.is_file() and not path.name.startswith((*names, "."))
        ]
    if is_real:
        raise SchemaError(
            "data/raw has data that is not from this demo, so nothing was written. "
            "{{ "Delete the stage demo_data in dvc.yaml" if cookiecutter.data_versioning == "dvc" else "Delete the rule for the synthetic dataset in the Makefile" }}"
        )
    write_samples(make_synthetic_data(), manifest, seed=DEMO_SEED)
    write_samples(make_scoring_data(load_brief(paths)), scoring, seed=DEMO_SEED + 1)
    logger.info("wrote synthetic demo data to data/raw")


def run(paths: Paths) -> None:
    """Check the manifest and every sample, and write the interim dataset and the report.

    Args:
        paths: Project paths.
    """
    brief = load_brief(paths)
    config = load_training_config(paths)
    source = paths.root / config.data.raw_path
    if brief.status == "ready" and "demo_group" in _read_csv(source):
        raise SchemaError(
            "project_brief.yaml is ready but data.raw_path in configs/training.yaml "
            "still points to the synthetic demo data"
        )
    frame = validate_schema(read_raw(source), brief)
    folder = source.parent / FILES
    frame, report = inspect_samples(frame, config.preprocessing, folder)
    write_json(paths.data_report, report)
    paths.unlisted_files.parent.mkdir(parents=True, exist_ok=True)
    unlisted = find_unlisted(frame, folder)
    paths.unlisted_files.write_text("".join(f"{name}\n" for name in unlisted), encoding="utf-8")
    for kind, entry in report["warnings"].items():
        logger.warning("%d samples: %s", entry["count"], kind.replace("_", " "))
    if unlisted:
        logger.warning(
            "%d files are not in the manifest; see data/interim/%s",
            len(unlisted),
            paths.unlisted_files.name,
        )
    fail_on_problems(report, "reports/data_report.json has their IDs.")
    write_rows(frame, paths.dataset, paths)
    logger.info("validated %d samples", len(frame))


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
