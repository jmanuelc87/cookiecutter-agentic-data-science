    @property
    def outcome_columns(self) -> list[str]:
        """Columns that hold the answer and must never be model inputs."""
        return [self.target_column]
