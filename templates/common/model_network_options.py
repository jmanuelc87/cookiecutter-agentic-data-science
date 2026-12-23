def network_options(config: TrainingConfig) -> dict[str, Any]:
    """Collect the settings that all networks share.

    Args:
        config: Training settings.

    Returns:
        Arguments for the network estimators.
    """
    pretrained = config.model.pretrained.model_dump()
    return {
        **config.training.model_dump(),
        "preprocessing": config.preprocessing.model_dump(),
        "augmentation": config.augmentation.model_dump(),
        "pretrained": pretrained if config.model.source == "pretrained" else None,
        "seed": config.seed,
        "device": config.device,
    }
