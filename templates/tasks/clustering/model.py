{% set prefix = "{prefix}" if cookiecutter.framework == "pytorch" else "" %}
"""Build, fit, save and load the chosen model, and assign rows to groups."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from ..brief import Brief
{% if cookiecutter.data_type == "text" %}
from ..config import (
    CandidateConfig,
    PreprocessingConfig,
    TrainingConfig,
    read_json,
    write_json,
)
{% else %}
from ..config import CandidateConfig, TrainingConfig, read_json, write_json
{% endif %}
{% if cookiecutter.framework == "pytorch" %}
from ..evaluation import FittedModel, assign_groups, split_values
{% else %}
from ..evaluation import FittedModel, assign_groups
{% endif %}
from ..features import build_features, build_preprocessor, feature_columns
{% if cookiecutter.framework == "pytorch" %}
from .network import SampleEmbedder
{% endif %}

{% include "common/model_bundle.py" %}


def candidate_models(config: TrainingConfig, brief: Brief) -> dict[str, CandidateConfig]:
    """List the models that take part in model selection: one for each allowed number of groups.

    Args:
        config: Training settings.
        brief: Project brief.

    Returns:
        Candidates by name, in the order of `configs/training.yaml`.
    """
{% if cookiecutter.framework == "pytorch" %}
    prefix = "pretrained_" if config.model.source == "pretrained" else ""
{% endif %}
    numbers = range(brief.number_of_groups.minimum, brief.number_of_groups.maximum + 1)
    return {
        f"{{ prefix }}{candidate.name}_{number}": candidate.model_copy(
            update={
                "name": f"{{ prefix }}{candidate.name}_{number}",
                "params": {**candidate.params, "n_clusters": number},
            }
        )
        for candidate in config.candidates
        for number in numbers
    }


{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
{% include "common/model_network_options.py" %}


{% endif %}
def build_estimator(candidate: CandidateConfig, config: TrainingConfig) -> Any:
    """Create the unfitted model for one candidate.

    Args:
        candidate: Entry returned by `candidate_models`.
        config: Training settings.

    Returns:
        A scikit-learn clustering model.
    """
{% if cookiecutter.framework == "sklearn" %}
    # AGENT:EXTEND model
{% endif %}
    # Add a branch for each new `kind` used in configs/training.yaml. Rows are assigned to the
    # nearest group center, so the model should find round groups.
{% if cookiecutter.framework == "pytorch" %}
    if candidate.kind == "k_means":
        network = {**candidate.params}
        groups = {name: network.pop(name) for name in ("n_clusters", "n_init") if name in network}
        return Pipeline(
            [
                ("embed", SampleEmbedder(**network_options(config), **network)),
                ("model", KMeans(random_state=config.seed, **groups)),
            ]
        )
{% else %}
    if candidate.kind == "k_means":
        return KMeans(random_state=config.seed, **candidate.params)
{% endif %}
    raise ValueError(f"unknown model kind in configs/training.yaml: {candidate.kind}")


def fit_estimator(estimator: Any, frame: pd.DataFrame, brief: Brief) -> Pipeline:
    """Fit preprocessing and model together, on the given rows only.

    Args:
        estimator: Unfitted model, or a pipeline whose first steps run {{ "before" if cookiecutter.data_type == "tabular" else "after" }} the preprocessing.
        frame: Training data with features.
        brief: Project brief.

    Returns:
        The fitted pipeline.
    """
    features = frame[feature_columns(frame, brief)]
    steps = estimator.steps if isinstance(estimator, Pipeline) else [("model", estimator)]
    if brief.assign_new_rows and not hasattr(steps[-1][1], "predict"):
        raise ValueError(
            f"{type(steps[-1][1]).__name__} cannot assign new rows, but project_brief.yaml sets "
            "assign_new_rows to true"
        )
{% if cookiecutter.data_type == "tabular" %}
    steps = [*steps[:-1], ("preprocess", build_preprocessor(features)), steps[-1]]
    return Pipeline(steps).fit(features)
{% elif cookiecutter.framework == "sklearn" %}
    return Pipeline([("preprocess", build_preprocessor(features)), *steps]).fit(features)
{% else %}
    pipeline = Pipeline([("preprocess", build_preprocessor(features)), *steps])
    if isinstance(steps[0][1], SampleEmbedder):
        # Early stopping holds out training rows with the project's split strategy.
        steps[0][1].set_params(split_strategy=brief.split.strategy)
        return pipeline.fit(features, embed__split_values=split_values(frame, brief))
    return pipeline.fit(features)
{% endif %}


{% include "common/model_fit_candidate.py" %}


{% include "common/model_store.py" %}


def predict_rows(bundle: ModelBundle, frame: pd.DataFrame, brief: Brief) -> pd.DataFrame:
    """Assign validated raw rows to groups.

    Args:
        bundle: Trained model.
        frame: Result of `validate_schema`.
        brief: Project brief.

    Returns:
        The row IDs, the group and the distance to its center. A large distance means that the row
        does not fit any group well.
    """
    if not hasattr(bundle.model.pipeline.named_steps["model"], "predict"):
        raise ValueError("this model cannot assign new rows; choose another one and train again")
{% if cookiecutter.data_type == "text" %}
    settings = PreprocessingConfig.model_validate(bundle.metadata["preprocessing"])
    inputs = build_features(frame, settings)
{% else %}
    inputs = build_features(frame)
{% endif %}
    check_features(bundle, inputs)
    groups, distances = assign_groups(bundle.model, inputs)
    return frame[brief.id_columns].assign(group=groups, distance=distances)
