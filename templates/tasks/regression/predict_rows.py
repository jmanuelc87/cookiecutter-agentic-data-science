def predict_rows(bundle: ModelBundle, frame: pd.DataFrame, brief: Brief) -> pd.DataFrame:
    """Predict validated raw rows.

    Args:
        bundle: Trained model.
        frame: Result of `validate_schema`.
        brief: Project brief.

    Returns:
        The row IDs and the predicted value.
    """
{% if cookiecutter.data_type == "text" %}
    settings = PreprocessingConfig.model_validate(bundle.metadata["preprocessing"])
    inputs = build_features(frame, settings)
{% else %}
    inputs = build_features(frame)
{% endif %}
    check_features(bundle, inputs)
    result = frame[brief.id_columns].assign(prediction=bundle.model.pipeline.predict(inputs))
    limits = brief.valid_range
    low = -math.inf if limits.minimum is None else limits.minimum
    high = math.inf if limits.maximum is None else limits.maximum
    if outside := int((~result["prediction"].between(low, high)).sum()):
        logger.warning("%d predictions are outside the valid_range of the brief", outside)
    return result
