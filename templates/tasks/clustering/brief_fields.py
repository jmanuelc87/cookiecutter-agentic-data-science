    purpose: str = Field(min_length=1)
    features: list[str] = Field(min_length=1)
    number_of_groups: GroupLimits
    minimum_group_size: Annotated[float, Field(ge=0, lt=0.5)]
    assign_new_rows: bool
