    @property
    def outcome_columns(self) -> list[str]:
        """Columns that hold the answer; there are none, because nobody knows the groups."""
        return []
{% if cookiecutter.data_type == "tabular" %}

    @model_validator(mode="after")
    def _split_column_is_not_a_feature(self) -> Self:
        if self.split.column in self.features:
            raise ValueError("split.column cannot be one of the features")
        return self
{% endif %}
