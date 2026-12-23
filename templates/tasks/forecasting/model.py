"""Build, fit, save and load the chosen model, and forecast new periods."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
{% if cookiecutter.framework == "sklearn" %}
from sklearn.ensemble import HistGradientBoostingRegressor
{% endif %}
from sklearn.pipeline import Pipeline

from ..brief import Brief
from ..config import CandidateConfig, TrainingConfig, read_json, write_json
{% if cookiecutter.framework == "pytorch" %}
from ..evaluation import FittedModel, NaiveForecast, forecast, times_of, window_index
{% else %}
from ..evaluation import FittedModel, NaiveForecast, forecast, times_of
{% endif %}
from ..features import build_features, build_preprocessor, feature_columns
{% if cookiecutter.framework == "pytorch" %}
from .network import WindowForecaster
{% endif %}

{% include "common/model_bundle.py" %}


{% include "common/model_candidates.py" %}


def build_estimator(candidate: CandidateConfig, config: TrainingConfig) -> Any:
    """Create the unfitted estimator for one candidate.

    Args:
        candidate: Entry returned by `candidate_models`.
        config: Training settings.

    Returns:
        An estimator with the scikit-learn interface.
    """
{% if cookiecutter.framework == "sklearn" %}
    # AGENT:EXTEND model
    # Add a branch for each new `kind` used in configs/training.yaml.
    if candidate.kind == "gradient_boosting":
        # Built-in early stopping would hold out random rows, not the latest ones.
        return HistGradientBoostingRegressor(
            early_stopping=False, random_state=config.seed, **candidate.params
        )
{% else %}
    if candidate.kind == "mlp":
        return WindowForecaster(seed=config.seed, device=config.device, **candidate.params)
{% endif %}
    raise ValueError(f"unknown model kind in configs/training.yaml: {candidate.kind}")


def fit_estimator(estimator: Any, frame: pd.DataFrame, brief: Brief) -> Pipeline:
    """Fit preprocessing and estimator together, on the given rows only.

    Args:
        estimator: Unfitted estimator.
        frame: Training rows created by `build_features`.
        brief: Project brief.

    Returns:
        The fitted pipeline. It predicts values relative to the level and scale of each row.
    """
    features = frame[feature_columns(frame, brief)]
    target = (frame[brief.target_column] - frame["level"]) / frame["scale"]
    if isinstance(estimator, NaiveForecast):
        return Pipeline([("model", estimator)]).fit(features, target)
    pipeline = Pipeline([("preprocess", build_preprocessor(features)), ("model", estimator)])
{% if cookiecutter.framework == "pytorch" %}
    return pipeline.fit(features, target, model__index=window_index(frame, brief))
{% else %}
    return pipeline.fit(features, target)
{% endif %}


{% include "common/model_fit_candidate.py" %}


{% include "common/model_store.py" %}


def predict_rows(bundle: ModelBundle, frame: pd.DataFrame, brief: Brief) -> pd.DataFrame:
    """Forecast the periods after the end of the available data.

    Args:
        bundle: Trained model.
        frame: Result of `validate_schema`: the recent history of every series, and the periods to
            forecast if the brief lists columns that are known in advance.
        brief: Project brief.

    Returns:
        The series ID, the forecast origin, the timestamp, the step and the prediction.
    """
    inputs = build_features(frame, brief)
    check_features(bundle, inputs)
    origins = times_of(inputs, "origin")
    latest = inputs[origins == origins.max()].reset_index(drop=True)
    columns = [*brief.series_id_columns, "origin", brief.time_column, "step"]
    return latest[columns].assign(prediction=forecast(bundle.model, latest, brief))
