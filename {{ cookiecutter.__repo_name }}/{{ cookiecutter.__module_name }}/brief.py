"""Load and validate `project_brief.yaml`."""

import sys
from typing import Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

from .config import Paths, StrictModel, load_yaml

DEMO_TEXT = "DEMO:"
DEMO_COLUMN = "demo_"
DEMO_SENSITIVITY = "synthetic"

{% if cookiecutter.task == "classification" %}
Metric = Literal["roc_auc", "average_precision", "f1", "accuracy", "balanced_accuracy", "log_loss"]
{% else %}
Metric = Literal["r2", "mae", "rmse"]
{% endif %}


class SplitBrief(StrictModel):
    """How rows are divided between training and test data."""

    strategy: Literal["random", "group", "time"]
    column: str | None = None

    @model_validator(mode="after")
    def _column_matches_strategy(self) -> Self:
        if self.strategy == "random" and self.column is not None:
            raise ValueError("split.column must be empty when split.strategy is random")
        if self.strategy != "random" and not self.column:
            raise ValueError(f"split.column is required when split.strategy is {self.strategy}")
        return self


class ExternalServices(StrictModel):
    """What may leave this machine. A person must decide this."""

    data_allowed: bool
    run_data_allowed: bool
    cloud_gpu_allowed: bool


class Brief(StrictModel):
    """Facts about the project that code cannot infer."""

    status: Literal["demo", "ready"]
    business_problem: str = Field(min_length=1)
    decision_supported: str = Field(min_length=1)
    target_column: str = Field(min_length=1)
    id_columns: list[str] = Field(min_length=1)
    prediction_time: str = Field(min_length=1)
    unavailable_at_prediction: list[str]
    primary_metric: Metric
    minimum_score: float
    split: SplitBrief
    data_sensitivity: Literal["synthetic", "public", "internal", "confidential", "restricted"]
    external_services: ExternalServices
    other_constraints: list[str]

    @model_validator(mode="after")
    def _columns_have_one_role(self) -> Self:
        roles = [self.target_column, *self.id_columns, *self.unavailable_at_prediction]
        if len(set(roles)) != len(roles):
            raise ValueError(
                "target_column, id_columns and unavailable_at_prediction must not overlap"
            )
        if self.split.column in {self.target_column, *self.unavailable_at_prediction}:
            raise ValueError("split.column cannot be the target or an unavailable column")
        return self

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
        columns = {self.target_column, *self.id_columns, *self.unavailable_at_prediction}
        if self.split.column:
            columns.add(self.split.column)
        return columns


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
