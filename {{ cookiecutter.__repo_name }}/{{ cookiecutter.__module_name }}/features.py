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
        frame: Validated data, with or without the target.

    Returns:
        A copy of the data with extra feature columns.
    """
    result = frame.copy()
    # AGENT:EXTEND features
    # Add row-wise features here. Never use the target.
    result["tickets_per_year"] = result["support_tickets"] / (result["tenure_months"] / 12 + 1)
    result["log_monthly_spend"] = np.log1p(result["monthly_spend"])
    return result


def feature_columns(frame: pd.DataFrame, brief: Brief) -> list[str]:
    """List the model inputs, leaving out the target, IDs and split column.

    Args:
        frame: Data returned by `build_features`.
        brief: Project brief.

    Returns:
        Feature names in data order.
    """
    return [name for name in frame.columns if name not in brief.non_feature_columns]


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Create the unfitted preprocessing for the given feature columns.

    Args:
        features: Training features, used only for column names and types.

    Returns:
        A transformer that must be fitted on training data only.
    """
    numeric = features.select_dtypes("number").columns.tolist()
    categorical = [name for name in features.columns if name not in numeric]
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ]
    )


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
