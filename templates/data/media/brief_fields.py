    group_column: str | None
    independence_confirmed_by: str | None
    involves_people: bool
    is_sensitive: bool
    usage_permission: str = Field(min_length=1)
    data_source: str = Field(min_length=1)
    data_license: str = Field(min_length=1)
{% if cookiecutter.data_type == "text" %}
    languages: list[str] = Field(min_length=1)
{% else %}
    recording_conditions: str | None
{% endif %}
    examples_in_local_reports: bool
