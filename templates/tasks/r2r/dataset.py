{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set files = cookiecutter.__r2r_pair != "T2T" %}
"""The manifest of pairs: loading, checks, the report about the data and the synthetic pairs."""

import argparse
import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import numpy as np
import pandas as pd

from . import synthetic
from .brief import Brief, load_brief
from .config import Paths, PreprocessingConfig, load_training_config, setup_logging, write_json
from .files import Content, SampleError
from .resources import input_kind, output_kind

logger = logging.getLogger(__name__)

DEMO_PAIRS = 2000
DEMO_SEED = 7

PAIR_ID, INPUT_ID = "pair_id", "input_id"
SIDES = ("input", "output")
KINDS = {"input": input_kind, "output": output_kind}
# Written by `make predict`. Rows with this mark are not used for training unless the brief allows it.
GENERATED = "synthetic"
# What a synthetic pair shows. Real data does not have this column.
CONCEPT = "demo_concept"
# Read as text, so that IDs keep their zeros and texts such as "NA" are not missing values.
TEXT_COLUMNS = (
    PAIR_ID,
    INPUT_ID,
    *(f"{side}_{part}" for side in SIDES for part in ("text", "path", "sha256", "fingerprint")),
)
MISSING = ("", "NA", "N/A", "NaN", "nan", "NULL", "null", "None")


{% include "common/schema_column.py" %}


# AGENT:EXTEND data-schema
# Describe every column of the manifest. Keep make_synthetic_data in line with this schema.
# A text is in the column input_text or output_text. The name of a file is in input_path or
# output_path, relative to the folder inputs or outputs next to the manifest.
SCHEMA: dict[str, Column] = {
    PAIR_ID: Column("text"),
    INPUT_ID: Column("text"),
    "input_{{ "text" if input == "text" else "path" }}": Column("text"),
    "output_{{ "text" if output == "text" else "path" }}": Column("text"),
    CONCEPT: Column("text"),
}


def make_synthetic_data(n_pairs: int = DEMO_PAIRS, seed: int = DEMO_SEED) -> pd.DataFrame:
    """Create the manifest of seeded synthetic pairs that match `SCHEMA`.

    The tests always use this function, so they never need real data.

    Args:
        n_pairs: Number of pairs.
        seed: Random seed.

    Returns:
        Manifest rows. `write_pairs` creates the files.
    """
    concepts = synthetic.draw_concepts(n_pairs, np.random.default_rng(seed))
    names = [f"{seed:03d}-{position:05d}" for position in range(n_pairs)]
    frame = pd.DataFrame(
        {
            PAIR_ID: [f"P{name}" for name in names],
            INPUT_ID: [f"I{name}" for name in names],
{% for side, kind, suffix in [["input", input, input], ["output", output, output]] %}
{% if kind == "text" %}
            "{{ side }}_text": "",
{% else %}
            "{{ side }}_path": [f"{{ side[0] | upper }}{name}.{{ {"image": "png", "audio": "wav"}[kind] }}" for name in names],
{% endif %}
{% endfor %}
            CONCEPT: [" ".join(concept) for concept in concepts],
        }
    )
{% if "text" in [input, output] %}
    limits = load_training_config(Paths()).preprocessing
    pairs = [_make_pair(frame, position, seed, limits) for position in range(n_pairs)]
{% if input == "text" %}
    frame["input_text"] = [str(pair[0]) for pair in pairs]
{% endif %}
{% if output == "text" %}
    frame["output_text"] = [str(pair[1]) for pair in pairs]
{% endif %}
{% endif %}
    return frame


def _make_pair(
    frame: pd.DataFrame, position: int, seed: int, limits: PreprocessingConfig
) -> tuple[Content, Content]:
    color, shape = str(frame[CONCEPT].iloc[position]).split()
    # Another seed starts at another position, so that new pairs have new texts.
    number = position + (seed - DEMO_SEED) * DEMO_PAIRS
    rng = np.random.default_rng([seed, position])
    return synthetic.make_pair((color, shape), number, rng, limits)


def write_pairs(
    frame: pd.DataFrame, manifest: Path, limits: PreprocessingConfig, *, seed: int
) -> None:
    """Write a synthetic manifest{% if files %} and its files{% endif %}.

    Args:
        frame: Result of `make_synthetic_data`, or of `make_scoring_data`.
        manifest: File to write.
        limits: Limits of both sides.
        seed: Seed that `frame` was created with.
    """
{% if files %}
{% for side, kind in [["input", input], ["output", output]] if kind != "text" %}
    ({{ "manifest.parent" }} / "{{ side }}s").mkdir(parents=True, exist_ok=True)
{% endfor %}
    for position in range(len(frame)):
        pair = _make_pair(frame, position, seed, limits)
{% for side, kind, index in [["input", input, 0], ["output", output, 1]] if kind != "text" %}
{% if side == "output" %}
        if "output_path" in frame:
            path = manifest.parent / "outputs" / Path(frame["output_path"].iloc[position]).stem
            output_kind.write(np.asarray(pair[1]), path, limits.output, generated=False)
{% else %}
        path = manifest.parent / "inputs" / Path(frame["input_path"].iloc[position]).stem
        input_kind.write(np.asarray(pair[0]), path, limits.input, generated=False)
{% endif %}
{% endfor %}
{% endif %}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # The manifest of new inputs, which have no pair, does not say what they show.
    columns = [name for name in frame if name != CONCEPT or PAIR_ID in frame]
    frame[columns].to_csv(manifest, index=False)


def content_column(frame: pd.DataFrame, side: str) -> str:
    """Find the column with the texts or file names of one side.

    Args:
        frame: Manifest rows.
        side: `input` or `output`.

    Returns:
        Column name.
    """
    present = [name for name in (f"{side}_text", f"{side}_path") if name in frame]
    if len(present) != 1:
        raise SchemaError(f"the manifest needs exactly one column of {side}_text and {side}_path")
    if present[0].endswith("_text") and KINDS[side].NAME != "text":
        raise SchemaError(f"{side}_text is only for texts; use {side}_path")
    return present[0]


def values(frame: pd.DataFrame, side: str) -> list[str | Path]:
    """List the texts or files of one side.

    Args:
        frame: Manifest rows with full paths.
        side: `input` or `output`.

    Returns:
        Texts as `str` and files as `Path`.
    """
    column = content_column(frame, side)
    return [Path(value) if column.endswith("_path") else str(value) for value in frame[column]]


def load_contents(frame: pd.DataFrame, side: str, limits: PreprocessingConfig) -> list[Any]:
    """Read all texts, images or sounds of one side, as the model sees them.

    Args:
        frame: Manifest rows with full paths.
        side: `input` or `output`.
        limits: Limits of both sides.

    Returns:
        One entry for each row.
    """
    return [KINDS[side].load(value, getattr(limits, side)) for value in values(frame, side)]


def _resolve_paths(frame: pd.DataFrame, manifest: Path) -> pd.DataFrame:
    """Turn file names into full paths and reject those that lead elsewhere."""
    for side in SIDES:
        column, folder = f"{side}_path", manifest.parent / f"{side}s"
        if column not in frame:
            continue
        root = folder.resolve()

        def is_safe(value: str, folder: Path = folder, root: Path = root) -> bool:
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts:
                return False
            if "\\" in value or PureWindowsPath(value).drive:
                return False
            # Following links shows whether one of them leads outside the folder.
            return (folder / value).resolve().is_relative_to(root)

        safe = frame[column].map(is_safe).astype(bool)
        if not safe.all():
            raise SchemaError(
                f"{(~safe).sum()} values of {column} are absolute, contain `..` or lead outside "
                f"the folder {side}s: pairs {_names(frame, ~safe)}"
            )
        # An empty name stays empty, so that `inspect_pairs` reports the missing side.
        full = [str(folder / value) if value.strip() else "" for value in frame[column]]
        frame = frame.assign(**{column: full})
    return frame


def _names(frame: pd.DataFrame, rows: Any) -> list[str]:
    ids = frame[PAIR_ID] if PAIR_ID in frame else frame[INPUT_ID]
    return [str(name) for name in ids[rows]]


{% include "data/media/manifest_csv.py" %}


def read_raw(path: Path) -> pd.DataFrame:
    """Read a manifest without changing it or the files that it lists.

    Args:
        path: Manifest. Its files are in the folders `inputs` and `outputs` next to it.

    Returns:
        One row for each pair, with full paths.
    """
    # AGENT:EXTEND data-loading
    # Read other kinds of manifests here. Never write to data/raw.
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Check the data section of configs/training.yaml."
        )
    frame = _read_csv(path)
    for name in (PAIR_ID, INPUT_ID):
        if name in frame and (frame[name].str.strip() == "").any():
            raise SchemaError(f"{name} has empty values")
    return _resolve_paths(frame, path)


def read_rows(file: Path, paths: Paths) -> pd.DataFrame:
    """Read pairs that an earlier step wrote with `write_rows`.

    Args:
        file: Validated dataset, or one of the splits.
        paths: Project paths.

    Returns:
        Manifest rows with full paths.
    """
    return _resolve_paths(_read_csv(file), _manifest(paths))


def write_rows(frame: pd.DataFrame, file: Path, paths: Paths) -> None:
    """Write manifest rows with relative paths, so that they are the same on every machine.

    Args:
        frame: Manifest rows with full paths.
        file: Destination.
        paths: Project paths.
    """
    for side in SIDES:
        if (column := f"{side}_path") in frame:
            folder = _manifest(paths).parent / f"{side}s"
            names = [Path(value).relative_to(folder).as_posix() for value in frame[column]]
            frame = frame.assign(**{column: names})
    file.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(file, index=False)


def _manifest(paths: Paths) -> Path:
    return paths.root / load_training_config(paths).data.raw_path


def validate_schema(
    frame: pd.DataFrame, brief: Brief, *, for_prediction: bool = False
) -> pd.DataFrame:
    """Check a manifest against `SCHEMA` and the project brief.

    Error messages contain column names and counts, never data values.

    Args:
        frame: Manifest rows.
        brief: Project brief.
        for_prediction: Only `input_id` and the input are needed.

    Returns:
        The rows, for predictions without everything else.
    """
    problems = []
    if GENERATED in frame and not for_prediction:
        generated = frame[GENERATED].astype(str).str.lower().isin(("true", "1", "1.0"))
        if generated.any() and not brief.generated_training_data_allowed:
            raise SchemaError(_generated_message(int(generated.sum())))
        frame = frame.drop(columns=GENERATED)
    undeclared = {brief.group_column, brief.split.column} - {None} - set(SCHEMA)
    if undeclared:
        raise SchemaError(f"columns named in project_brief.yaml but not in SCHEMA: {undeclared}")
    column = content_column(frame, "input")
    required = [INPUT_ID, column] if for_prediction else list(SCHEMA)
    if missing := [name for name in required if name not in frame]:
        problems.append(f"missing columns: {missing}")
    if unexpected := [name for name in frame if name not in SCHEMA and name not in required]:
        problems.append(f"unexpected columns: {unexpected}")
    if frame.empty:
        problems.append("the manifest has no rows")
    for name in required:
        if name in frame and name in SCHEMA:
            problems.extend(_column_problems(frame[name], SCHEMA[name]))
    unique = INPUT_ID if for_prediction else PAIR_ID
    if not missing and frame.duplicated(unique).any():
        problems.append(f"duplicate values in {unique}")
    if problems:
        raise SchemaError("; ".join(problems))
    return frame[required]


{% include "common/column_problems.py" %}


def _generated_message(number: int) -> str:
    return (
        f"{number} pairs were generated by a model. Training on them can make a model worse, so it "
        "needs generated_training_data_allowed: true in project_brief.yaml. Ask the user"
    )


def inspect_pairs(
    frame: pd.DataFrame,
    limits: PreprocessingConfig,
    folder: Path | None = None,
    sides: tuple[str, ...] = SIDES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Open both sides of every pair, describe them and collect everything that looks wrong.

    Nothing is deleted or repaired. A person decides what happens to each pair.

    Args:
        frame: Manifest rows with full paths.
        limits: Limits of both sides.
        folder: Folder of the manifest, to find files that it does not name, or None.
        sides: Sides to open; only `input` for predictions.

    Returns:
        The rows with a content hash, a fingerprint and the description of each side, and a report
        with counts and IDs. Pairs under `problems` cannot be used.
    """
    problems: dict[str, list[str]] = defaultdict(list)
    report: dict[str, Any] = {"pairs": len(frame), "problems": {}, "warnings": {}}
    tables = [frame]
    names = _names(frame, slice(None))
    for side in sides:
        kind = KINDS[side]
        warnings: dict[str, list[str]] = defaultdict(list)
        described: list[dict[str, Any]] = []
        for name, value in zip(names, values(frame, side), strict=True):
            try:
                # A path without a name is the current folder.
                if value in ("", Path()) or not str(value).strip():
                    raise SampleError("missing_side")
                sample = kind.check(value, getattr(limits, side))
            except SampleError as error:
                problems[f"{side}_{error.kind}"].append(name)
                described.append({f"{side}_sha256": None, f"{side}_fingerprint": None})
                continue
            for warning in sample.warnings:
                warnings[warning].append(name)
            described.append(
                {
                    f"{side}_sha256": sample.sha256,
                    f"{side}_fingerprint": sample.fingerprint,
                    **{f"{side}_{key}": number for key, number in sample.description.items()},
                }
            )
        table = pd.DataFrame(described, index=frame.index)
        hashes, prints = table[f"{side}_sha256"], table[f"{side}_fingerprint"].fillna("")
        warnings["duplicate"] = _names(frame, hashes.notna() & hashes.duplicated(keep=False))
        copies = table.groupby(hashes)[f"{side}_sha256"].transform("size").fillna(1)
        similar = kind.find_similar(prints, prints)
        warnings["near_duplicate"] = _names(frame, similar > copies.to_numpy())
        report["warnings"][side] = _entries(warnings)
        report[f"{side}_description"] = {
            name: {
                "minimum": float(table[name].min()),
                "median": float(table[name].median()),
                "maximum": float(table[name].max()),
            }
            for name in (f"{side}_{number}" for number in kind.NUMBERS)
            if name in table
        }
        tables.append(table)
    if len(sides) == 2:
        outputs = frame.groupby(INPUT_ID)[INPUT_ID].transform("size")
        repeated = sorted(set(frame[INPUT_ID][outputs > 1]))
        report["inputs_with_several_outputs"] = {"count": len(repeated), "ids": repeated}
    report["problems"] = _entries(problems)
    report["unlisted_files"] = len(find_unlisted(frame, folder)) if folder else 0
    return pd.concat(tables, axis=1), report


def _entries(found: dict[str, list[str]]) -> dict[str, Any]:
    return {kind: {"count": len(ids), "ids": ids} for kind, ids in sorted(found.items()) if ids}


def find_unlisted(frame: pd.DataFrame, folder: Path) -> list[str]:
    """Find files that no pair names. Hidden files are left out.

    Args:
        frame: Manifest rows with full paths.
        folder: Folder of the manifest.

    Returns:
        Paths relative to the folder.
    """
    listed = {
        str(value) for side in SIDES if f"{side}_path" in frame for value in values(frame, side)
    }
    found = (path for side in SIDES for path in (folder / f"{side}s").rglob("*") if path.is_file())
    return sorted(
        path.relative_to(folder).as_posix()
        for path in found
        if str(path) not in listed and not path.name.startswith(".")
    )


def find_generated(frame: pd.DataFrame, paths: Paths) -> list[str]:
    """Find pairs that a model created, even if the manifest does not say so.

    Generated files are recognized by the mark in their metadata, and by their content if it is
    still in `data/generated`.{% if output == "text" %} A text counts only together with its input, because a model and a
    person can write the same text.{% endif %}


    Args:
        frame: Result of `inspect_pairs`.
        paths: Project paths.

    Returns:
        IDs of the pairs.
    """
    known: set[Any] = set()
    for manifest in sorted(paths.generated.glob("*/manifest.csv")):
        rows = _read_csv(manifest)
{% if output == "text" %}
        known |= set(zip(rows[INPUT_ID], rows["output_sha256"], strict=True))
    keys = zip(frame[INPUT_ID], frame["output_sha256"], strict=True)
    found = pd.Series([key in known for key in keys], index=frame.index)
{% else %}
        known |= set(rows["output_sha256"])
    found = frame["output_sha256"].isin(known) | frame["input_sha256"].isin(known)
{% endif %}
{% for side, kind in [["input", input], ["output", output]] if kind != "text" %}
    found |= np.array([{{ side }}_kind.is_marked(Path(value)) for value in values(frame, "{{ side }}")])
{% endfor %}
    return _names(frame, found)


def fail_on_problems(report: dict[str, Any], hint: str) -> None:
    """Stop if there are pairs that cannot be used.

    Args:
        report: Result of `inspect_pairs`.
        hint: Where a person finds the details.
    """
    if report["problems"]:
        counts = {kind: entry["count"] for kind, entry in report["problems"].items()}
        raise SchemaError(
            f"some pairs cannot be used: {counts}. {hint} Nothing was deleted or repaired"
        )


def read_batch(source: Path, brief: Brief, limits: PreprocessingConfig) -> pd.DataFrame:
    """Read and check new inputs for the predict step.

    Args:
        source: Manifest of the new inputs.
        brief: Project brief.
        limits: Limits of both sides.

    Returns:
        One row for each input.
    """
    frame = validate_schema(read_raw(source), brief, for_prediction=True)
    _, report = inspect_pairs(frame, limits, sides=("input",))
    fail_on_problems(report, f"Inputs: {report['problems']}.")
    return frame


def hash_data(path: Path) -> str:
    """Compute a SHA-256 hash of a manifest and the content of its inputs and outputs.

    Args:
        path: Manifest.

    Returns:
        Hexadecimal digest.
    """
    digest = hashlib.sha256()
    folders = [path.parent / f"{side}s" for side in SIDES]
    files = sorted(file for folder in folders for file in folder.rglob("*") if file.is_file())
    for file in (path, *files):
        name = file.relative_to(path.parent).as_posix()
        with file.open("rb") as stream:
            content = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(f"{name}\0{content}\n".encode())
    return digest.hexdigest()


def make_scoring_data(n_inputs: int = 12) -> pd.DataFrame:
    """Create a small synthetic manifest of new inputs.

    Args:
        n_inputs: Number of inputs.

    Returns:
        Manifest rows without outputs. The concept stays, because `write_pairs` needs it.
    """
    frame = make_synthetic_data(n_inputs, DEMO_SEED + 1)
    return frame[[INPUT_ID, content_column(frame, "input"), CONCEPT]]


def write_demo_data(paths: Paths) -> None:
    """Write the synthetic pairs, and separate inputs for the predict step.

    Args:
        paths: Project paths.
    """
    raw = paths.root / "data" / "raw"
    manifest, scoring = raw / "manifest.csv", raw / "scoring" / "manifest.csv"
    is_real = manifest.exists() and CONCEPT not in _read_csv(manifest)
    names = tuple(f"{side}{seed:03d}-" for side in "IO" for seed in (DEMO_SEED, DEMO_SEED + 1))
    for folder in (raw / "inputs", raw / "outputs", scoring.parent):
        is_real |= any(
            path.is_file() and path != scoring and not path.name.startswith((*names, "."))
            for path in folder.rglob("*")
        )
    if is_real:
        raise SchemaError(
            "data/raw has data that is not from this demo, so nothing was written. "
{% if cookiecutter.data_versioning == "dvc" %}
            "Delete the stage demo_data in dvc.yaml"
{% else %}
            "Delete the rule that writes the demo data in the Makefile"
{% endif %}
        )
    limits = load_training_config(paths).preprocessing
    write_pairs(make_synthetic_data(), manifest, limits, seed=DEMO_SEED)
    write_pairs(make_scoring_data(), scoring, limits, seed=DEMO_SEED + 1)
    logger.info("wrote synthetic demo pairs to data/raw")


def run(paths: Paths) -> None:
    """Validate the pairs, report what is wrong with them and save a clean copy.

    Args:
        paths: Project paths.
    """
    config = load_training_config(paths)
    brief = load_brief(paths)
    source = paths.root / config.data.raw_path
    frame = validate_schema(read_raw(source), brief)
    frame, report = inspect_pairs(frame, config.preprocessing, source.parent)
    generated = [] if report["problems"] else find_generated(frame, paths)
    report["generated_pairs"] = {"count": len(generated), "ids": generated}
    write_json(paths.data_report, report)
    unlisted = "".join(f"{name}\n" for name in find_unlisted(frame, source.parent))
    paths.unlisted_files.parent.mkdir(parents=True, exist_ok=True)
    paths.unlisted_files.write_text(unlisted, encoding="utf-8")
    for side, warnings in report["warnings"].items():
        for kind, entry in warnings.items():
            logger.warning("%s: %d pairs are %s", side, entry["count"], kind.replace("_", " "))
    fail_on_problems(report, "See reports/data_report.json.")
    if generated and not brief.generated_training_data_allowed:
        raise SchemaError(_generated_message(len(generated)))
    write_rows(frame, paths.dataset, paths)
    logger.info("validated %d pairs", len(frame))


def main() -> None:
    """Run one of the data commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["demo", "validate"])
    command = parser.parse_args().command
    setup_logging()
    if command == "demo":
        write_demo_data(Paths())
    else:
        run(Paths())


if __name__ == "__main__":
    main()
