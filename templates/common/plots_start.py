    """Create the figures for the last evaluation.

    Args:
        model: Fitted model.
        test: Test data{% if cookiecutter.task in ["classification", "regression", "forecasting"] %} with features and target{% endif %}.
        brief: Project brief.
        folder: Destination folder.

    Returns:
        The files that were written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
