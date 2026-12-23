{% set classification = cookiecutter.task == "classification" %}
"""Build, fit, save and load the chosen model, and predict new rows."""

{% if classification %}
{% else %}
import logging
import math
{% endif %}
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
{% if cookiecutter.framework == "sklearn" %}
{% if classification %}
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
{% else %}
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
{% endif %}
{% endif %}
from sklearn.pipeline import Pipeline

from ..brief import Brief
from ..config import CandidateConfig, TrainingConfig, read_json, write_json
{% if classification %}
from ..evaluation import (
    FittedModel,
    class_probabilities,
    predict_labels,
{% if cookiecutter.framework == "pytorch" %}
    split_values,
{% endif %}
)
{% elif cookiecutter.framework == "pytorch" %}
from ..evaluation import FittedModel, split_values
{% else %}
from ..evaluation import FittedModel
{% endif %}
from ..features import build_features, build_preprocessor, feature_columns
{% if cookiecutter.framework == "pytorch" %}
from .network import TabularEstimator
{% endif %}

{% if not classification %}
logger = logging.getLogger(__name__)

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
{% if classification %}
    if candidate.kind == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=config.seed, **candidate.params)
{% else %}
    if candidate.kind == "ridge":
        return Ridge(random_state=config.seed, **candidate.params)
{% endif %}
    if candidate.kind == "gradient_boosting":
        # Built-in early stopping would ignore the project's split strategy.
{% if classification %}
        return HistGradientBoostingClassifier(
{% else %}
        return HistGradientBoostingRegressor(
{% endif %}
            early_stopping=False, random_state=config.seed, **candidate.params
        )
{% else %}
    if candidate.kind == "mlp":
        return TabularEstimator(seed=config.seed, device=config.device, **candidate.params)
{% endif %}
    raise ValueError(f"unknown model kind in configs/training.yaml: {candidate.kind}")


def fit_estimator(estimator: Any, frame: pd.DataFrame, brief: Brief) -> Pipeline:
    """Fit preprocessing and estimator together, on the given rows only.

    Args:
        estimator: Unfitted estimator.
        frame: Training data with features and target.
        brief: Project brief.

    Returns:
        The fitted pipeline.
    """
    features = frame[feature_columns(frame, brief)]
    pipeline = Pipeline([("preprocess", build_preprocessor(features)), ("model", estimator)])
{% if cookiecutter.framework == "pytorch" %}
    if isinstance(estimator, TabularEstimator):
        # Early stopping holds out training rows with the project's split strategy.
        estimator.set_params(split_strategy=brief.split.strategy)
        return pipeline.fit(
            features, frame[brief.target_column], model__split_values=split_values(frame, brief)
        )
{% endif %}
    return pipeline.fit(features, frame[brief.target_column])


{% include "common/model_fit_candidate.py" %}


{% include "common/model_store.py" %}


{% include "tasks/" ~ cookiecutter.task ~ "/predict_rows.py" %}
