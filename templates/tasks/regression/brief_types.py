Metric = Literal["r2", "mae", "rmse"]


class ValidRange(StrictModel):
    """Smallest and largest possible target value; None means no limit."""

    minimum: float | None
    maximum: float | None

    @model_validator(mode="after")
    def _limits_are_ordered(self) -> Self:
        if self.minimum is not None and self.maximum is not None and self.minimum >= self.maximum:
            raise ValueError("valid_range.minimum must be below valid_range.maximum")
        return self
