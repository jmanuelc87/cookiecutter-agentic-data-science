{% set output = cookiecutter.output_resource %}
"""Generate outputs for new inputs, and mark all of them as generated."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..brief import load_brief
from ..config import Paths, load_training_config, read_json, setup_logging
from ..dataset import GENERATED, INPUT_ID, load_contents, read_batch
from ..resources import PAIR, output_kind
from .model import R2RModel, choose_device

logger = logging.getLogger(__name__)


def run(paths: Paths, source: Path | None = None) -> Path:
    """Generate one output for each new input.

    Outputs are in `data/generated/<run_id>`. The ID has the training run and a hash of inputs and
    settings, so the same inputs always use the same folder. Nothing is written to `data/raw`.

    Args:
        paths: Project paths.
        source: Manifest of new inputs; defaults to `data.scoring_path` in the training config.

    Returns:
        The folder.
    """
    config = load_training_config(paths)
    source = source or paths.root / config.data.scoring_path
    model = R2RModel.load(paths.model, choose_device(config.device))
    limits, settings = model.config.preprocessing, model.config.generation
    frame = read_batch(source, load_brief(paths), limits)
    inputs = load_contents(frame, "input", limits)
    outputs = model.generate(inputs, seed=settings.seed)

    metadata = read_json(paths.model / "metadata.json")
    details = json.dumps(settings.model_dump(), sort_keys=True)
    digest = hashlib.sha256(details.encode())
    for name, value in zip(frame[INPUT_ID], inputs, strict=True):
        digest.update(f"{name}\0".encode())
        digest.update(value.encode() if isinstance(value, str) else np.asarray(value).tobytes())
    run_id = f"{metadata['run_id']}-{digest.hexdigest()[:8]}"
    folder = paths.generated / run_id
{% if output == "text" %}
    folder.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame({INPUT_ID: frame[INPUT_ID], "output_text": outputs})
    # The same hash as in `make data`, so that generated texts can be found again. A model can
    # also write nothing.
    results["output_sha256"] = [
        output_kind.check(text, limits.output).sha256 if text.strip() else "" for text in outputs
    ]
{% else %}
    (folder / "outputs").mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame({INPUT_ID: frame[INPUT_ID]})
    files = [
        # The position is the name, because an ID could contain characters that a file name cannot.
        output_kind.write(
            np.asarray(content),
            folder / "outputs" / f"{position:06d}",
            limits.output,
            generated=True,
        )
        for position, content in enumerate(outputs)
    ]
    results["output_path"] = [f"outputs/{file.name}" for file in files]
    results["output_sha256"] = [hashlib.sha256(file.read_bytes()).hexdigest() for file in files]
{% endif %}
    results["pair"] = PAIR
    results["model_run"] = metadata["run_id"]
    results["model_commit"] = metadata["git_commit"] or "none"
    record = read_json(paths.training_record) if paths.training_record.exists() else None
    is_same = record is not None and record["tracking"]["run_id"] == metadata["run_id"]
    version = record["tracking"]["model_version"] if record is not None and is_same else None
    results["model_version"] = version or "not registered"
    results["seed"] = settings.seed
    results["generation_settings"] = details
    results[GENERATED] = "true"
    results.to_csv(folder / "manifest.csv", index=False)
    (paths.generated / "latest.txt").write_text(f"{run_id}\n", encoding="utf-8")
    logger.info("generated %d outputs in data/generated/%s", len(outputs), run_id)
    return folder


def main() -> None:
    """Parse the command line and generate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="manifest of new inputs")
    arguments = parser.parse_args()
    setup_logging()
    run(Paths(), arguments.input)


if __name__ == "__main__":
    main()
