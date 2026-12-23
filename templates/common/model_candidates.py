def candidate_models(config: TrainingConfig, brief: Brief) -> dict[str, CandidateConfig]:
    """List the models that take part in model selection.

    Args:
        config: Training settings.
        brief: Project brief.

    Returns:
        Candidates by name, in the order of `configs/training.yaml`.
    """
    return {candidate.name: candidate for candidate in config.candidates}
