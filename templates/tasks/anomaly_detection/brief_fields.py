    label_column: str | None
    alert_budget: Annotated[float, Field(gt=0, lt=0.5)]
    training_may_contain_anomalies: bool
