"""Load and validate `project_brief.yaml`."""

{% set task = cookiecutter.task %}
import sys
{% if task == "forecasting" %}
from collections import Counter
from typing import Any, Literal, Self
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import Field, ValidationError, field_validator, model_validator
{% elif task == "r2r" %}
from typing import Any, Literal, Self

from pydantic import Field, ValidationError, model_validator
{% elif task == "regression" %}
from collections import Counter
from typing import Any, Literal, Self

from pydantic import Field, ValidationError, model_validator
{% else %}
from collections import Counter
from typing import Annotated, Any, Literal, Self

from pydantic import Field, ValidationError, model_validator
{% endif %}

from .config import Paths, StrictModel, load_yaml

DEMO_TEXT = "DEMO:"
DEMO_COLUMN = "demo_"
DEMO_SENSITIVITY = "synthetic"

{% include "tasks/" ~ cookiecutter.task ~ "/brief_types.py" %}


{% if task == "forecasting" %}
class SplitBrief(StrictModel):
    """How the data is divided. Forecasting always trains on the past and tests on the future."""

    strategy: Literal["time"]
    column: str = Field(min_length=1)


{% else %}
class SplitBrief(StrictModel):
    """How {{ "pairs" if task == "r2r" else "rows" }} are divided between training and test data."""

    strategy: Literal["random", "group", "time"]
    column: str | None = None

    @model_validator(mode="after")
    def _column_matches_strategy(self) -> Self:
        if self.strategy == "random" and self.column is not None:
            raise ValueError("split.column must be empty when split.strategy is random")
        if self.strategy != "random" and not self.column:
            raise ValueError(f"split.column is required when split.strategy is {self.strategy}")
        return self


{% endif %}
class ExternalServices(StrictModel):
    """What may leave this machine. A person must decide this."""

    data_allowed: bool
    run_data_allowed: bool
    cloud_gpu_allowed: bool


{% if task == "r2r" %}
{% include "tasks/r2r/brief.py" %}
{% else %}
class Brief(StrictModel):
    """Facts about the project that code cannot infer."""

    status: Literal["demo", "ready"]
    business_problem: str = Field(min_length=1)
    decision_supported: str = Field(min_length=1)
{% include "tasks/" ~ task ~ "/brief_fields.py" %}
{% if task != "forecasting" %}
    id_columns: list[str] = Field(min_length=1)
{% endif %}
{% if cookiecutter.data_type != "tabular" %}
{% include "data/media/brief_fields.py" %}
{% endif %}
    prediction_time: str = Field(min_length=1)
    unavailable_at_prediction: list[str]
    primary_metric: Metric
{% if task in ["anomaly_detection", "clustering"] %}
    minimum_score: float | None
    reviewer: str | None
{% else %}
    minimum_score: float
{% endif %}
    split: SplitBrief
    data_sensitivity: Literal["synthetic", "public", "internal", "confidential", "restricted"]
    external_services: ExternalServices
    other_constraints: list[str]

    @model_validator(mode="after")
    def _columns_have_one_role(self) -> Self:
        roles = Counter(
            [
                *self.outcome_columns,
                *self.id_columns,
                *self.unavailable_at_prediction,
{% if task == "forecasting" %}
                *self.known_in_advance,
{% elif task == "clustering" and cookiecutter.data_type == "tabular" %}
                *self.features,
{% endif %}
            ]
        )
        if repeated := sorted(name for name, count in roles.items() if count > 1):
            raise ValueError(f"these columns are named more than once: {repeated}")
{% if task == "forecasting" %}
        if self.split.column != self.time_column:
            raise ValueError("split.column must be the time_column")
{% else %}
        if self.split.column in {*self.outcome_columns, *self.unavailable_at_prediction}:
            raise ValueError("split.column cannot be an outcome or unavailable column")
{% endif %}
        return self

{% include "tasks/" ~ task ~ "/brief_checks.py" %}
{% if cookiecutter.data_type != "tabular" %}

{% include "data/media/brief_checks.py" %}
{% endif %}

{% if task in ["anomaly_detection", "clustering"] %}
    @model_validator(mode="after")
    def _has_acceptance_rule(self) -> Self:
        if self.minimum_score is None and not self.reviewer:
            raise ValueError("set minimum_score, reviewer or both, so results can be accepted")
        return self

{% endif %}
    @model_validator(mode="after")
    def _ready_has_no_demo_values(self) -> Self:
        if self.status == "ready":
            leftovers = find_demo_values(self.model_dump())
            if leftovers:
                raise ValueError(f"status is ready but demo values remain in: {leftovers}")
        return self

    @property
    def non_feature_columns(self) -> set[str]:
        """Columns that must never be used as model inputs."""
        columns = {*self.outcome_columns, *self.id_columns, *self.unavailable_at_prediction}
        if self.split.column:
            columns.add(self.split.column)
{% if cookiecutter.data_type != "tabular" %}
        if self.group_column:
            columns.add(self.group_column)
{% endif %}
        return columns
{% endif %}


def find_demo_values(content: dict[str, Any]) -> list[str]:
    """List the fields that still hold values from the synthetic demo.

    Args:
        content: Brief content as a plain mapping.

    Returns:
        Dotted names of the fields with demo values or blank text.
    """
    found = []

    def visit(name: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                visit(f"{name}.{key}" if name else key, item)
        elif isinstance(value, list):
            for item in value:
                visit(name, item)
        elif isinstance(value, str) and (
            not value.strip() or value.startswith((DEMO_TEXT, DEMO_COLUMN))
        ):
            found.append(name)

    visit("", content)
    if content.get("data_sensitivity") == DEMO_SENSITIVITY:
        found.append("data_sensitivity")
    return list(dict.fromkeys(found))


def load_brief(paths: Paths) -> Brief:
    """Load and validate the project brief.

    Args:
        paths: Project paths.

    Returns:
        The validated brief.
    """
    return Brief.model_validate(load_yaml(paths.brief))


def main() -> int:
    """Validate the brief and print a short summary.

    Returns:
        Process exit code.
    """
    try:
        brief = load_brief(Paths())
    except (ValidationError, ValueError) as error:
        print(f"project_brief.yaml is not valid:\n{error}", file=sys.stderr)
        return 1
    print(f"project_brief.yaml is valid (status: {brief.status})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
