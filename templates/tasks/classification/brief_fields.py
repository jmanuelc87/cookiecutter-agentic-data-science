    target_column: str = Field(min_length=1)
    positive_class: Label | None
    classes: list[Label] | None
    error_costs: dict[str, Annotated[float, Field(gt=0)]]
