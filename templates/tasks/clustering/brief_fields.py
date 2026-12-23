    purpose: str = Field(min_length=1)
{% if cookiecutter.data_type == "tabular" %}
    features: list[str] = Field(min_length=1)
{% endif %}
    number_of_groups: GroupLimits
    minimum_group_size: Annotated[float, Field(ge=0, lt=0.5)]
    assign_new_rows: bool
