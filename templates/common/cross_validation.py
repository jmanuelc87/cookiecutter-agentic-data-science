def cross_validate(
    fit: Fit, frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> dict[str, Scores]:
    """Cross-validate on training data, fitting everything inside each fold.

    Args:
        fit: Fits preprocessing and model on the rows it receives.
        frame: Training data.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Mean and standard deviation of every metric.
    """
    return summarize(
        [
            score_model(finish_model(fit, train, brief, config), validation, brief, config)
            for train, validation in fold_frames(frame, brief, config)
        ]
    )
