    target_column: str = Field(min_length=1)
    time_column: str = Field(min_length=1)
    frequency: str
    time_zone: str
    horizon: int = Field(ge=1)
    series_id_columns: list[str]
    seasonal_period: int | None = Field(ge=2)
    known_in_advance: list[str]
