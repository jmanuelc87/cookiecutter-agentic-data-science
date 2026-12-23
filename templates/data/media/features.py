"""The model inputs, shared by training and prediction."""

import logging

import pandas as pd
{% if cookiecutter.framework == "sklearn" %}
from sklearn.pipeline import Pipeline
{% endif %}

from . import samples
from .brief import Brief, load_brief
{% if cookiecutter.data_type == "text" %}
from .config import (
    Paths,
    PreprocessingConfig,
    load_evaluation_config,
    load_training_config,
    setup_logging,
)
{% else %}
from .config import Paths, load_evaluation_config, setup_logging
{% endif %}
from .dataset import read_rows, write_rows
from .evaluation import split_frame

logger = logging.getLogger(__name__)


{% if cookiecutter.data_type == "text" %}
def build_features(
    frame: pd.DataFrame, settings: PreprocessingConfig | None = None
) -> pd.DataFrame:
    """Clean the texts. Each result depends only on the same row.

    Anything learned from several texts, such as a vocabulary, belongs in {% if cookiecutter.framework == "sklearn" %}`build_preprocessor`{% else %}`Inputs.fit`{% endif %},
    which sees training data only.

    Args:
        frame: Manifest rows, with texts or with paths of text files.
        settings: Preprocessing settings; the defaults if missing.

    Returns:
        A copy with the cleaned texts in the column `text`.
    """
    result = frame.drop(columns="path", errors="ignore")
    # AGENT:EXTEND features
    # Change `samples.clean` for other cleaning steps. Never use the target.
    return result.assign(text=samples.load_texts(frame, settings or PreprocessingConfig()))
{% else %}
def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare the rows for the model. The files stay on disk and the model reads them itself.

    Anything learned from several samples, such as an average, belongs in `Inputs.fit`, which sees
    training data only.

    Args:
        frame: Manifest rows.

    Returns:
        A copy of the rows.
    """
    # AGENT:EXTEND features
    # Change `samples.preprocess` or `samples.load` for other preprocessing. Never use the target.
    return frame.copy()
{% endif %}


def feature_columns(frame: pd.DataFrame, brief: Brief) -> list[str]:
    """List the model inputs: only the samples themselves, never an ID, a group or the answer.

    Args:
        frame: Data returned by `build_features`.
        brief: Project brief.

    Returns:
        The column with the {{ "texts" if cookiecutter.data_type == "text" else "paths" }}.
    """
    names = [samples.content_column(frame)]
    return [name for name in names if name not in brief.non_feature_columns]


{% if cookiecutter.framework == "sklearn" %}
def build_preprocessor(features: pd.DataFrame) -> Pipeline:
    """Create the unfitted TF-IDF features.

    Args:
        features: Training features.

    Returns:
        A transformer that must be fitted on training data only.
    """
    content = samples.simple_features(reduced={{ cookiecutter.task in ["anomaly_detection", "clustering"] }})
    return Pipeline([("select", samples.SelectContent()), *content.steps])
{% else %}
def build_preprocessor(features: pd.DataFrame) -> samples.SelectContent:
    """Create the first step of every model. The networks do the rest, one batch at a time.

    Args:
        features: Training features.

    Returns:
        A transformer that selects the {{ "texts" if cookiecutter.data_type == "text" else "paths" }}.
    """
    return samples.SelectContent()
{% endif %}


def run(paths: Paths) -> None:
    """Prepare the rows and write the training and test files.

    Whole samples are divided, before anything is cut into parts. So all parts of one sample are
    always on the same side.

    Args:
        paths: Project paths.
    """
    brief = load_brief(paths)
{% if cookiecutter.data_type == "text" %}
    settings = load_training_config(paths).preprocessing
    frame = build_features(read_rows(paths.dataset, paths), settings)
{% else %}
    frame = build_features(read_rows(paths.dataset, paths))
{% endif %}
    train, test = split_frame(frame, brief, load_evaluation_config(paths))
    write_rows(test, paths.test, paths)
    write_rows(train, paths.train, paths)
    logger.info("wrote %d training rows and %d test rows", len(train), len(test))


if __name__ == "__main__":
    setup_logging()
    run(Paths())
