{% set task = cookiecutter.task %}
EXAMPLES = 12


def write_examples(model: FittedModel, test: pd.DataFrame, brief: Brief, folder: Path) -> None:
    """Copy a few test samples for a person to look at, if the brief allows it.

{% if task == "classification" %}
    These are the samples with the lowest probability of their actual class.
{% elif task == "regression" %}
    These are the samples with the largest errors.
{% elif task == "anomaly_detection" %}
    These are the most unusual samples.
{% else %}
    These are the samples that fit their group worst.
{% endif %}
    The folder is ignored by Git. Nothing may send it to the tracking tool or the documentation.

    Args:
        model: Fitted model.
        test: Test data.
        brief: Project brief.
        folder: Destination; earlier examples are deleted.
    """
    shutil.rmtree(folder, ignore_errors=True)
    if not brief.examples_in_local_reports:
        return
{% if task == "classification" %}
    probabilities, classes = class_probabilities(model, test)
    actual = [classes.index(label) for label in test[brief.target_column]]
    interest = -probabilities[np.arange(len(test)), actual]
{% elif task == "regression" %}
    interest = np.abs(model.pipeline.predict(test) - test[brief.target_column].to_numpy())
{% elif task == "anomaly_detection" %}
    interest = anomaly_scores(model.pipeline, test)
{% else %}
    _, interest = assign_groups(model, test)
{% endif %}
    chosen = test.iloc[np.argsort(-interest, kind="stable")[:EXAMPLES]]
    folder.mkdir(parents=True)
    for rank, value in enumerate(chosen[samples.content_column(test)], start=1):
        samples.write_example(value, folder / f"{rank:02d}")
    ranks = [f"{rank:02d}" for rank in range(1, len(chosen) + 1)]
    chosen[brief.id_columns].assign(file=ranks).to_csv(folder / "index.csv", index=False)
