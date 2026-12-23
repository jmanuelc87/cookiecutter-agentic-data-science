{% set task = cookiecutter.task %}
"""One feature pipeline, shared by training and prediction."""

import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .brief import Brief, load_brief
from .config import Paths, load_evaluation_config, setup_logging
from .evaluation import split_frame

logger = logging.getLogger(__name__)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add features that depend only on the values in the same row.

    Anything learned from several rows, such as a mean or a category encoding,
    belongs in `build_preprocessor`, which is fitted on training data only.

    Args:
        frame: Validated data, {{ {"anomaly_detection": "with or without the label", "clustering": "in any order"}.get(task, "with or without the target") }}.

    Returns:
        A copy of the data with extra feature columns.
    """
    result = frame.copy()
    # AGENT:EXTEND features
{% if task == "anomaly_detection" %}
    # Add row-wise features here. Never use the label.
{% elif task == "clustering" %}
    # Add row-wise features here, then list them under `features` in project_brief.yaml.
{% else %}
    # Add row-wise features here. Never use the target.
{% endif %}
{% if task == "anomaly_detection" %}
    result["log_amount"] = np.log1p(result["amount"])
{% elif task == "clustering" %}
    result["log_basket_value"] = np.log1p(result["basket_value"])
{% else %}
    result["tickets_per_year"] = result["support_tickets"] / (result["tenure_months"] / 12 + 1)
    result["log_monthly_spend"] = np.log1p(result["monthly_spend"])
{% endif %}
    return result


{% if task == "clustering" %}
def feature_columns(frame: pd.DataFrame, brief: Brief) -> list[str]:
    """List the model inputs: only the features named in the brief, never an ID.

    Args:
        frame: Data returned by `build_features`.
        brief: Project brief.

    Returns:
        Feature names in the order of the brief.
    """
    if missing := [name for name in brief.features if name not in frame]:
        raise ValueError(f"features in project_brief.yaml that are not in the data: {missing}")
    if excluded := sorted(brief.non_feature_columns & set(brief.features)):
        raise ValueError(f"these columns must not be features: {excluded}")
    return brief.features
{% else %}
def feature_columns(frame: pd.DataFrame, brief: Brief) -> list[str]:
    """List the model inputs, leaving out the {{ "label" if task == "anomaly_detection" else "target" }}, IDs and split column.

    Args:
        frame: Data returned by `build_features`.
        brief: Project brief.

    Returns:
        Feature names in data order.
    """
    return [name for name in frame.columns if name not in brief.non_feature_columns]
{% endif %}


{% include "data/tabular/preprocessor.py" %}


def run(paths: Paths) -> None:
    """Build features and write the training and test files.

    Args:
        paths: Project paths.
    """
    brief = load_brief(paths)
    frame = build_features(pd.read_csv(paths.dataset))
    train, test = split_frame(frame, brief, load_evaluation_config(paths))
    paths.train.parent.mkdir(parents=True, exist_ok=True)
    test.to_csv(paths.test, index=False)
    train.to_csv(paths.train, index=False)
    logger.info("wrote %d training rows and %d test rows", len(train), len(test))


if __name__ == "__main__":
    setup_logging()
    run(Paths())
