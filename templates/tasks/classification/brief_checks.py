    @model_validator(mode="after")
    def _classes_and_costs_match(self) -> Self:
        if (self.positive_class is None) == (self.classes is None):
            raise ValueError("set positive_class for two classes, or classes for more, not both")
        if self.classes is None:
            expected = {"false_positive", "false_negative"}
        else:
            expected = {str(label) for label in self.classes}
            if len(self.classes) < 3 or len(expected) < len(self.classes):
                raise ValueError("classes must list at least three different classes")
        if set(self.error_costs) != expected:
            raise ValueError(f"error_costs needs exactly these entries: {sorted(expected)}")
        return self

    @property
    def outcome_columns(self) -> list[str]:
        """Columns that hold the answer and must never be model inputs."""
        return [self.target_column]
