def _label_problems(frame: pd.DataFrame, brief: Brief) -> list[str]:
    name = brief.label_column
    if name and name in frame and not frame[name].isin([0, 1]).all():
        return [f"{name} must be 1 for anomalies and 0 for all other rows"]
    return []
