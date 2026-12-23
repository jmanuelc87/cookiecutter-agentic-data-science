    @model_validator(mode="after")
    def _metric_matches_labels(self) -> Self:
        if (self.primary_metric in LABELED_METRICS) != (self.label_column is not None):
            raise ValueError(
                f"primary_metric {self.primary_metric} does not fit label_column: with labels use "
                f"one of {sorted(LABELED_METRICS)}, without labels use a stability metric"
            )
        return self

    @property
    def outcome_columns(self) -> list[str]:
        """Columns that hold the answer and must never be model inputs."""
        return [self.label_column] if self.label_column else []
