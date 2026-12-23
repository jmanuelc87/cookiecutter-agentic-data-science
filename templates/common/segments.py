{% set name = {"classification": "error_rate", "anomaly_detection": "alert_rate"}.get(cookiecutter.task, "mean_error") %}
{% set value = "flagged" if cookiecutter.task == "anomaly_detection" else "error" %}
MINIMUM_SEGMENT_ROWS = 5


def _segments(
    {{ value }}: pd.Series, test: pd.DataFrame, brief: Brief
) -> dict[str, list[dict[str, Any]]]:
    """Average {{ "the alerts" if cookiecutter.task == "anomaly_detection" else "the error of each row" }} by {{ "feature" if cookiecutter.data_type == "tabular" else "description" }}, leaving out small segments."""
    # AGENT:EXTEND error-analysis
    # Add the segments that matter for the decision in project_brief.yaml.
    result = {}
{% if cookiecutter.data_type == "tabular" %}
    for name in feature_columns(test, brief):
{% else %}
    for name in samples.description_columns(test):
{% endif %}
        values = test[name]
        if pd.api.types.is_numeric_dtype(values) and values.nunique() > 4:
            values = pd.qcut(values, 4, duplicates="drop").astype(str)
        segments = {{ value }}.groupby(values.fillna("missing").astype(str)).agg(["size", "mean"])
        segments = segments[segments["size"] >= MINIMUM_SEGMENT_ROWS]
        result[name] = [
            {"segment": str(segment), "rows": int(row["size"]), "{{ name }}": float(row["mean"])}
            for segment, row in segments.iterrows()
        ]
    return result
