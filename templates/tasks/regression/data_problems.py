def _target_problems(frame: pd.DataFrame, brief: Brief) -> list[str]:
    name = brief.target_column
    if name not in frame:
        return []
    low, high = brief.valid_range.minimum, brief.valid_range.maximum
    outside = pd.Series(False, index=frame.index)
    if low is not None:
        outside |= frame[name] < low
    if high is not None:
        outside |= frame[name] > high
    if outside.any():
        return [f"{name} has {outside.sum()} values outside the valid_range of the brief"]
    return []
