{% set network = {"forecasting": "WindowForecaster", "anomaly_detection": "AutoencoderDetector", "clustering": "SampleEmbedder"}.get(cookiecutter.task, "TabularEstimator" if cookiecutter.data_type == "tabular" else "SampleEstimator") %}
{% set embeds = cookiecutter.task == "clustering" and cookiecutter.framework == "pytorch" %}
def used_device(pipeline: Pipeline) -> str:
    """Tell where the model was trained.

    Args:
        pipeline: Fitted pipeline.

    Returns:
        Device name.
    """
    return str(getattr(pipeline.named_steps["{{ "embed" if embeds else "model" }}"], "device_", "cpu"))


def save_model(bundle: ModelBundle, folder: Path) -> None:
    """Write preprocessing, model, settings and metadata to one folder.

    Args:
        bundle: Fitted model.
        folder: Destination; files from an earlier model are replaced.
    """
    folder.mkdir(parents=True, exist_ok=True)
    pipeline = bundle.model.pipeline
{% if cookiecutter.framework == "sklearn" %}
    joblib.dump(pipeline, folder / "pipeline.joblib")
{% else %}
    joblib.dump(pipeline.named_steps["preprocess"], folder / "preprocessor.joblib")
{% if embeds %}
    joblib.dump(pipeline.named_steps["model"], folder / "groups.joblib")
    pipeline.named_steps["embed"].save(folder)
{% else %}
    pipeline.named_steps["model"].save(folder)
{% endif %}
{% endif %}
    write_json(
        folder / "metadata.json",
        {
            "format_version": FORMAT_VERSION,
            "settings": bundle.model.settings,
            **bundle.metadata,
        },
    )


def load_model(folder: Path) -> ModelBundle:
    """Load a model folder written by `save_model`.

    Joblib files can run code when loaded, so only load models you trust.

    Args:
        folder: Model folder.

    Returns:
        The fitted model.
    """
    metadata = read_json(folder / "metadata.json")
    if metadata.pop("format_version") != FORMAT_VERSION:
        raise ValueError("the model was saved in an unsupported format; train again")
    settings = metadata.pop("settings")
{% if cookiecutter.framework == "sklearn" %}
    pipeline = joblib.load(folder / "pipeline.joblib")
{% else %}
    pipeline = Pipeline(
        [
            ("preprocess", joblib.load(folder / "preprocessor.joblib")),
{% if embeds %}
            ("embed", SampleEmbedder.load(folder)),
            ("model", joblib.load(folder / "groups.joblib")),
{% else %}
            ("model", {{ network }}.load(folder)),
{% endif %}
        ]
    )
{% endif %}
    return ModelBundle(FittedModel(pipeline, settings), metadata)


def check_features(bundle: ModelBundle, frame: pd.DataFrame) -> None:
    """Fail if the data lacks a feature that the model was trained with.

    Args:
        bundle: Trained model.
        frame: Data with features.
    """
    missing = [name for name in bundle.metadata["features"] if name not in frame]
    if missing:
        raise ValueError(f"the model needs features that are missing: {missing}; train again")
