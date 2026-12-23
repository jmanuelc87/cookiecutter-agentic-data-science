from typing import Any

import pytest
from pydantic import ValidationError

from {{ cookiecutter.__module_name }}.brief import Brief, load_brief
from {{ cookiecutter.__module_name }}.config import Paths, load_yaml


def ready_content() -> dict[str, Any]:
    return {
        "status": "ready",
        "business_problem": "Machines fail without warning.",
        "decision_supported": "Which machines are inspected this week.",
        "target_column": "outcome",
        "id_columns": ["row_id"],
        "prediction_time": "Every Monday at 06:00.",
        "unavailable_at_prediction": [],
        "primary_metric": load_yaml(Paths().brief)["primary_metric"],
        "minimum_score": 0.5,
        "split": {"strategy": "random", "column": None},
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
        ("target_column", "demo_target"),
        ("id_columns", ["demo_id"]),
        ("prediction_time", "DEMO: every month"),
        ("unavailable_at_prediction", ["demo_late"]),
        ("data_sensitivity", "synthetic"),
    ],
)
def test_ready_brief_rejects_demo_values(field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match=field):
        Brief.model_validate(ready_content() | {field: value})


@pytest.mark.parametrize(
    "split", [{"strategy": "group", "column": None}, {"strategy": "random", "column": "x"}]
)
def test_split_column_must_match_strategy(split: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match=r"split\.column"):
        Brief.model_validate(ready_content() | {"split": split})
