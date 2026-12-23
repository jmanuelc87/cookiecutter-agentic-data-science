Metric = Literal["silhouette", "davies_bouldin", "stability"]


class GroupLimits(StrictModel):
    """Smallest and largest allowed number of groups."""

    minimum: Annotated[int, Field(ge=2)]
    maximum: int

    @model_validator(mode="after")
    def _limits_are_ordered(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("number_of_groups.minimum must not exceed number_of_groups.maximum")
        return self
