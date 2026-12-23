def model_folder(settings: dict[str, Any]) -> Path:
    """Find the local copy of a model.

    Args:
        settings: Fields of `PretrainedConfig`.

    Returns:
        Its folder, which may not exist.
    """
    name = str(settings["model_id"]).replace("/", "--")
    return config.PRETRAINED_FOLDER / name / str(settings["revision"])


def require_model(settings: dict[str, Any]) -> Path:
    """Find the local copy of a model, or explain how to get it.

    Args:
        settings: Fields of `PretrainedConfig`.

    Returns:
        Its folder.
    """
    folder = model_folder(settings)
    if not (folder / SOURCE).exists():
        raise FileNotFoundError(
            f"the pretrained model {settings['model_id']} at commit {settings['revision']} is not "
            "on this machine. Ask a person to run `make fetch-model`"
        )
    return folder
