"""Score new rows with the saved preprocessing and model."""

import argparse
import logging
from pathlib import Path

import pandas as pd

from ..brief import load_brief
from ..config import Paths, load_training_config, setup_logging
from ..dataset import read_raw, validate_schema
{% if cookiecutter.task == "classification" %}
from ..evaluation import predict_labels
{% endif %}
from ..features import build_features
from .model import ModelBundle, load_model

logger = logging.getLogger(__name__)


def predict_frame(bundle: ModelBundle, frame: pd.DataFrame) -> pd.DataFrame:
    """Predict rows that already went through `build_features`.

    Args:
        bundle: Trained model.
        frame: Data with all feature columns.

    Returns:
{% if cookiecutter.task == "classification" %}
        One prediction per row, with class probabilities.
{% else %}
        One prediction per row.
{% endif %}
    """
    missing = [name for name in bundle.metadata["features"] if name not in frame]
    if missing:
        raise ValueError(f"the model needs features that are missing: {missing}; train again")
{% if cookiecutter.task == "classification" %}
    probabilities = bundle.pipeline.predict_proba(frame[bundle.metadata["features"]])
    classes = bundle.pipeline.classes_
    threshold = bundle.metadata["decision_threshold"]
    result = pd.DataFrame(
        {"prediction": predict_labels(probabilities, classes, threshold)}, index=frame.index
    )
    for position, label in enumerate(classes):
        result[f"probability_{label}"] = probabilities[:, position]
    return result
{% else %}
    predictions = bundle.pipeline.predict(frame[bundle.metadata["features"]])
    return pd.DataFrame({"prediction": predictions}, index=frame.index)
{% endif %}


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
    frame = validate_schema(read_raw(source), brief, for_prediction=True)
    predictions = predict_frame(load_model(paths.model), build_features(frame))
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([frame[brief.id_columns], predictions], axis=1).to_csv(destination, index=False)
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
