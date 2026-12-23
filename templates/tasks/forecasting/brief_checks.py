    @field_validator("frequency")
    @classmethod
    def _frequency_exists(cls, value: str) -> str:
        try:
            pd.tseries.frequencies.to_offset(value)
        except ValueError as error:
            raise ValueError("must be a pandas frequency such as h, D, W-MON or MS") from error
        return value

    @field_validator("time_zone")
    @classmethod
    def _time_zone_exists(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (KeyError, OSError, ValueError) as error:
            raise ValueError("must be a time zone such as UTC or Europe/Madrid") from error
        return value

    @property
    def outcome_columns(self) -> list[str]:
        """Columns that hold the answer and must never be model inputs."""
        return [self.target_column]

    @property
    def id_columns(self) -> list[str]:
        """Columns that together identify one raw row."""
        return [*self.series_id_columns, self.time_column]
