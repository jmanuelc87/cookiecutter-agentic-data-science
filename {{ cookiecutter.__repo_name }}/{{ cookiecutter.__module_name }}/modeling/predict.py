{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/predict.py" %}
{% else %}
"""Score new rows with the saved preprocessing and model."""

import argparse
import logging
from pathlib import Path

from ..brief import load_brief
{% if cookiecutter.data_type == "tabular" %}
from ..config import Paths, load_training_config, setup_logging
{% else %}
from ..config import Paths, PreprocessingConfig, load_training_config, setup_logging
{% endif %}
{% if cookiecutter.data_type == "tabular" %}
from ..dataset import read_raw, validate_schema
{% else %}
from ..dataset import read_batch
{% endif %}
from .model import load_model, predict_rows

logger = logging.getLogger(__name__)


def run(paths: Paths, source: Path | None = None, destination: Path | None = None) -> None:
    """Predict a batch of raw rows and save the result with the row IDs.

    Args:
        paths: Project paths.
        source: Raw rows; defaults to `data.scoring_path` in the training config.
        destination: Output file; defaults to `data/processed/predictions.csv`.
    """
    brief = load_brief(paths)
    source = source or paths.root / load_training_config(paths).data.scoring_path
    destination = destination or paths.predictions
{% if cookiecutter.data_type == "tabular" %}
    frame = validate_schema(read_raw(source), brief, for_prediction=True)
    predictions = predict_rows(load_model(paths.model), frame, brief)
{% else %}
    model = load_model(paths.model)
    settings = PreprocessingConfig.model_validate(model.metadata["preprocessing"])
    frame, _ = read_batch(source, brief, settings)
    predictions = predict_rows(model, frame, brief)
{% endif %}
    destination.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(destination, index=False)
    logger.info("wrote %d predictions", len(predictions))


def main() -> None:
    """Parse the command line and predict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="raw rows to score")
    parser.add_argument("--output", type=Path, help="where to write the predictions")
    arguments = parser.parse_args()
    setup_logging()
    run(Paths(), arguments.input, arguments.output)


if __name__ == "__main__":
    main()
{% endif %}
