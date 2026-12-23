def predict_rows(bundle: ModelBundle, frame: pd.DataFrame, brief: Brief) -> pd.DataFrame:
    """Predict validated raw rows.

    Args:
        bundle: Trained model.
        frame: Result of `validate_schema`.
        brief: Project brief.

    Returns:
        The row IDs, the predicted class and one probability column per class.
    """
{% if cookiecutter.data_type == "text" %}
    settings = PreprocessingConfig.model_validate(bundle.metadata["preprocessing"])
    inputs = build_features(frame, settings)
{% else %}
    inputs = build_features(frame)
{% endif %}
    check_features(bundle, inputs)
    probabilities, classes = class_probabilities(bundle.model, inputs)
    result = frame[brief.id_columns].copy()
    result["prediction"] = predict_labels(
        probabilities, classes, bundle.model.settings["decision_threshold"]
    )
    for position, label in enumerate(classes):
        result[f"probability_{label}"] = probabilities[:, position]
    return result
