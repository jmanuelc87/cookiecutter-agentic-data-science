{% set task = cookiecutter.task %}
def validate_schema(
    frame: pd.DataFrame, brief: Brief, *, for_prediction: bool = False
) -> pd.DataFrame:
    """Check raw data against `SCHEMA` and the project brief.

    Error messages contain column names and counts, never data values.

    Args:
        frame: Raw data.
        brief: Project brief.
{% if task == "forecasting" %}
        for_prediction: The rows are the history to forecast from. Rows after the last known
            target hold only the columns that are known in advance.
{% elif task == "clustering" %}
        for_prediction: Allow the columns that are unknown at prediction time to be missing.
{% else %}
        for_prediction: Allow the {{ "label" if task == "anomaly_detection" else "target" }} and the columns that are unknown at
            prediction time to be missing.
{% endif %}

    Returns:
        The data without columns that are not available at prediction time.
    """
{% if task in ["forecasting", "clustering"] %}
    late = set(brief.unavailable_at_prediction)
{% else %}
    late = {*brief.outcome_columns, *brief.unavailable_at_prediction}
{% endif %}
    undeclared = {*brief.non_feature_columns} - set(SCHEMA)
    if undeclared:
        raise SchemaError(f"columns named in project_brief.yaml but not in SCHEMA: {undeclared}")
    required = [name for name in SCHEMA if not (for_prediction and name in late)]
    problems = []
    if missing := [name for name in required if name not in frame]:
        problems.append(f"missing columns: {missing}")
    if unexpected := [name for name in frame if name not in SCHEMA]:
        problems.append(f"unexpected columns: {unexpected}")
    if frame.empty:
        problems.append("the data has no rows")
{% if task == "forecasting" %}
    past = frame
    if not missing and for_prediction:
        past = frame[~is_future(frame, brief)]
    for name in required:
        if name in frame:
            # Future rows need only what the brief lists as known in advance.
            in_future = name in {*brief.id_columns, *brief.known_in_advance}
            rows = frame if in_future else past
            problems.extend(_column_problems(rows[name], SCHEMA[name]))
{% else %}
    for name in required:
        if name in frame:
            problems.extend(_column_problems(frame[name], SCHEMA[name]))
{% endif %}
    if not missing and frame.duplicated(brief.id_columns).any():
        problems.append(f"duplicate row IDs in {brief.id_columns}")
{% if task != "clustering" %}
    if not problems:
        problems.extend(_{{ {"forecasting": "time", "anomaly_detection": "label"}.get(task, "target") }}_problems(frame, brief{% if task == "forecasting" %}, for_prediction=for_prediction{% endif %}))
{% endif %}
    if problems:
        raise SchemaError("; ".join(problems))
    dropped = late if for_prediction else set(brief.unavailable_at_prediction)
    return frame.drop(columns=[name for name in frame if name in dropped])


def _column_problems(values: pd.Series, column: Column) -> list[str]:
    name = values.name
    present = values.dropna()
    problems = []
    if not column.nullable and len(present) < len(values):
        problems.append(f"{name} has {len(values) - len(present)} missing values")
    if column.kind == "number" and not present.empty:
        if not pd.api.types.is_numeric_dtype(present):
            return [*problems, f"{name} is not numeric"]
        if column.minimum is not None and (present < column.minimum).any():
            problems.append(f"{name} has values below {column.minimum}")
        if column.maximum is not None and (present > column.maximum).any():
            problems.append(f"{name} has values above {column.maximum}")
    if column.allowed is not None and not present.isin(column.allowed).all():
        problems.append(f"{name} has values outside the allowed set")
    return problems


{% if task != "clustering" %}
{% include "tasks/" ~ task ~ "/data_problems.py" %}


{% endif %}
