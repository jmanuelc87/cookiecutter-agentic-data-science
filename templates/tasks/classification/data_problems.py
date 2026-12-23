def _target_problems(frame: pd.DataFrame, brief: Brief) -> list[str]:
    name = brief.target_column
    if name not in frame:
        return []
    found = set(frame[name])
    if brief.classes is not None:
        if found != set(brief.classes):
            return [f"{name} does not have exactly the classes listed in project_brief.yaml"]
    elif len(found) != 2 or brief.positive_class not in found:
        return [f"{name} must have two classes, one of them the positive_class of the brief"]
    return []
