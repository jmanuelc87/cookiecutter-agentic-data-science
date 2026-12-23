def fit_candidate(
    candidate: CandidateConfig, config: TrainingConfig, brief: Brief, frame: pd.DataFrame
) -> Pipeline:
    """Build a candidate and fit it with its preprocessing, on the given rows only.

    Args:
        candidate: Entry returned by `candidate_models`.
        config: Training settings.
        brief: Project brief.
        frame: Training rows.

    Returns:
        The fitted pipeline.
    """
    return fit_estimator(build_estimator(candidate, config), frame, brief)
