{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/tests/test_dataset.py" %}
{% else %}
{% if cookiecutter.task == "forecasting" %}
import numpy as np
{% endif %}
{% if cookiecutter.data_type != "tabular" %}
import json
import shutil
from pathlib import Path
{% if cookiecutter.data_type == "image" %}
from typing import Any
{% endif %}

{% endif %}
{% if cookiecutter.data_type != "tabular" %}
import numpy as np
{% endif %}
import pandas as pd
import pytest
{% if cookiecutter.data_type == "image" %}
from PIL import ExifTags, Image
{% elif cookiecutter.data_type == "audio" %}
import soundfile
{% endif %}

from {{ cookiecutter.__module_name }} import dataset, {% if cookiecutter.task == "forecasting" %}evaluation, {% endif %}features{% if cookiecutter.data_type != "tabular" %}, samples{% endif %}

from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import Paths{% if cookiecutter.data_type != "tabular" %}, TrainingConfig, read_json{% endif %}



def test_synthetic_data_matches_schema_and_brief(brief: Brief) -> None:
    raw = dataset.make_synthetic_data()
    clean = dataset.validate_schema(raw, brief)
    assert list(raw.columns) == list(dataset.SCHEMA)
    assert not set(brief.unavailable_at_prediction) & set(clean.columns)


def test_data_dictionary_describes_every_column() -> None:
    text = (Paths().root / "references" / "data-dictionary.md").read_text(encoding="utf-8")
    assert not [name for name in dataset.SCHEMA if f"`{name}`" not in text]


def test_synthetic_data_is_reproducible() -> None:
    pd.testing.assert_frame_equal(dataset.make_synthetic_data(), dataset.make_synthetic_data())


def test_schema_errors_name_the_column_but_not_the_values(brief: Brief) -> None:
    raw = dataset.make_synthetic_data()
    column = brief.id_columns[0]
    raw = pd.concat([raw, raw.head(1)])
    with pytest.raises(dataset.SchemaError, match="duplicate row IDs") as caught:
        dataset.validate_schema(raw, brief)
    assert str(raw[column].iloc[0]) not in str(caught.value)


def test_missing_and_unexpected_columns_are_rejected(brief: Brief) -> None:
    raw = dataset.make_synthetic_data()
    with pytest.raises(dataset.SchemaError, match="missing columns"):
        dataset.validate_schema(raw.drop(columns=brief.id_columns[0]), brief)
    with pytest.raises(dataset.SchemaError, match="unexpected columns"):
        dataset.validate_schema(raw.assign(surprise=1), brief)


{% if cookiecutter.task == "forecasting" %}
{% include "tasks/forecasting/test_time_series.py" %}
{% else %}
{% if cookiecutter.data_type == "tabular" %}
def test_features_do_not_depend_on_other_rows{% if cookiecutter.task == "anomaly_detection" %}_or_the_label{% elif cookiecutter.task != "clustering" %}_or_the_target{% endif %}(brief: Brief) -> None:
    clean = dataset.validate_schema(dataset.make_synthetic_data(), brief)
{% if cookiecutter.task == "clustering" %}
    expected = features.build_features(clean).head(10)
    actual = features.build_features(clean.head(10))
{% else %}
    expected = features.build_features(clean).drop(columns=brief.outcome_columns).head(10)
    actual = features.build_features(clean.drop(columns=brief.outcome_columns).head(10))
{% endif %}
    pd.testing.assert_frame_equal(actual, expected)
{% endif %}
{% endif %}
{% if cookiecutter.data_type != "tabular" %}
{% include "data/media/tests/test_manifest.py" %}


{% include "data/" ~ cookiecutter.data_type ~ "/test_samples.py" %}
{% endif %}
{% endif %}
