def candidate_models(config: TrainingConfig, brief: Brief) -> dict[str, CandidateConfig]:
    """List the models that take part in model selection.

    Args:
        config: Training settings.
        brief: Project brief.

    Returns:
        Candidates by name, in the order of `configs/training.yaml`.
    """
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
    prefix = "pretrained_" if config.model.source == "pretrained" else ""
    return {
        name: candidate.model_copy(update={"name": name})
        for candidate in config.candidates
        for name in [f"{prefix}{candidate.name}"]
    }
{% else %}
    return {candidate.name: candidate for candidate in config.candidates}
{% endif %}
