{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/tests/test_brief.py" %}
{% else %}
from typing import Any

import pytest
from pydantic import ValidationError

from {{ cookiecutter.__module_name }}.brief import Brief, load_brief
from {{ cookiecutter.__module_name }}.config import {{ "Paths" if cookiecutter.task == "anomaly_detection" else "Paths, load_yaml" }}


def ready_content() -> dict[str, Any]:
    return {
        "status": "ready",
        "business_problem": "Machines fail without warning.",
        "decision_supported": "Which machines are inspected this week.",
{% include "tasks/" ~ cookiecutter.task ~ "/test_brief_content.py" %}
{% if cookiecutter.task != "forecasting" %}
        "id_columns": ["{{ "row_id" if cookiecutter.data_type == "tabular" else "sample_id" }}"],
{% if cookiecutter.data_type != "tabular" %}
{% include "data/media/tests/ready_brief.py" %}
{% endif %}
{% endif %}
        "prediction_time": "Every Monday at 06:00.",
        "unavailable_at_prediction": [],
{% if cookiecutter.task == "anomaly_detection" %}
        "primary_metric": "average_precision",
{% else %}
        "primary_metric": load_yaml(Paths().brief)["primary_metric"],
{% endif %}
        "minimum_score": 0.5,
{% if cookiecutter.task in ["anomaly_detection", "clustering"] %}
        "reviewer": "Head of maintenance",
{% endif %}
{% if cookiecutter.task == "forecasting" %}
        "split": {"strategy": "time", "column": "day"},
{% else %}
        "split": {"strategy": "random", "column": None},
{% endif %}
        "data_sensitivity": "internal",
        "external_services": {
            "data_allowed": False,
            "run_data_allowed": False,
            "cloud_gpu_allowed": False,
        },
        "other_constraints": [],
    }


def test_project_brief_is_valid() -> None:
    load_brief(Paths())


def test_complete_ready_brief_is_accepted() -> None:
    assert Brief.model_validate(ready_content()).status == "ready"


@pytest.mark.parametrize("field", sorted(ready_content()))
def test_ready_brief_needs_every_field(field: str) -> None:
    content = ready_content()
    del content[field]
    with pytest.raises(ValidationError, match=field):
        Brief.model_validate(content)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("business_problem", "DEMO: something"),
        ("decision_supported", "   "),
{% include "tasks/" ~ cookiecutter.task ~ "/test_brief_demo.py" %}
        ("prediction_time", "DEMO: every month"),
        ("unavailable_at_prediction", ["demo_late"]),
        ("data_sensitivity", "synthetic"),
    ],
)
def test_ready_brief_rejects_demo_values(field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match=field):
        Brief.model_validate(ready_content() | {field: value})


{% if cookiecutter.task == "forecasting" %}
@pytest.mark.parametrize("strategy", ["random", "group"])
def test_only_time_splits_are_accepted(strategy: str) -> None:
    split = {"strategy": strategy, "column": "day"}
    with pytest.raises(ValidationError, match=r"split\.strategy"):
        Brief.model_validate(ready_content() | {"split": split})


def test_split_column_must_be_the_time_column() -> None:
    split = {"strategy": "time", "column": "shop"}
    with pytest.raises(ValidationError, match=r"split\.column"):
        Brief.model_validate(ready_content() | {"split": split})
{% else %}
@pytest.mark.parametrize(
    "split", [{"strategy": "group", "column": None}, {"strategy": "random", "column": "x"}]
)
def test_split_column_must_match_strategy(split: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match=r"split\.column"):
        Brief.model_validate(ready_content() | {"split": split})
{% endif %}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
{% include "tasks/" ~ cookiecutter.task ~ "/test_brief_invalid.py" %}
{% if cookiecutter.data_type != "tabular" %}
{% include "data/media/tests/brief_invalid.py" %}
{% endif %}
    ],
)
def test_contradictions_are_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Brief.model_validate(ready_content() | changes)
{% endif %}
