{% set task = cookiecutter.task %}
{% set stratified = task in ["classification", "anomaly_detection"] %}
{% set values = {"anomaly_detection": "labels", "clustering": "rows"}.get(task, "target") %}
{% set values_type = "pd.DataFrame" if task == "clustering" else "pd.Series" %}
{% set values_help = {
  "classification": "Target values, used to stratify ",
  "anomaly_detection": "Result of `split_labels`, used to spread known anomalies over ",
  "clustering": "Rows to split; only their number matters.",
}.get(task, "Target values.") %}
{% set values_of_frame = {
  "anomaly_detection": "split_labels(frame, brief)",
  "clustering": "frame",
}.get(task, "frame[brief.target_column]") %}
def _time_values(values: pd.Series) -> pd.Series:
    if values.isna().any():
        raise ValueError(f"split column {values.name} has missing values")
    if pd.api.types.is_numeric_dtype(values):
        return values
    return pd.to_datetime(values, utc=True)


def holdout_indices(
    strategy: str,
    {{ values }}: {{ values_type }},
    split_values: pd.Series | None,
    *,
    test_size: float,
    seed: int,
) -> Indices:
    """Split rows once, following the project's split strategy.

    Args:
        strategy: `random`, `group` or `time`.
        {{ values }}: {{ values_help }}{% if stratified %}random splits.{% endif %}

        split_values: Group or time of each row; not needed for `random`.
        test_size: Fraction of rows to hold out.
        seed: Random seed.

    Returns:
        Row positions of the training part and of the held-out part.
    """
    positions = np.arange(len({{ values }}))
    if strategy == "random":
{% if stratified %}
        train, test = train_test_split(
            positions, test_size=test_size, random_state=seed, stratify={{ values }}
        )
{% else %}
        train, test = train_test_split(positions, test_size=test_size, random_state=seed)
{% endif %}
        return np.sort(train), np.sort(test)
    if split_values is None:
        raise ValueError(f"split values are required for the {strategy} strategy")
    if strategy == "group":
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train, test = next(splitter.split(positions, groups=split_values))
        return train, test
    # Rows that share the cutoff time all go to the held-out part.
    times = _time_values(split_values)
    cutoff = times.sort_values().iloc[int(len(times) * (1 - test_size))]
    is_test = (times >= cutoff).to_numpy()
    if is_test.all():
        raise ValueError("the time split leaves no training rows; use a finer time column")
    return positions[~is_test], positions[is_test]


def cv_indices(
    strategy: str,
    {{ values }}: {{ values_type }},
    split_values: pd.Series | None,
    *,
    folds: int,
    seed: int,
) -> list[Indices]:
    """Create cross-validation folds, following the project's split strategy.

    Time folds always train on the past and validate on the future.

    Args:
        strategy: `random`, `group` or `time`.
        {{ values }}: {{ values_help }}{% if stratified %}random and group folds.{% endif %}

        split_values: Group or time of each row; not needed for `random`.
        folds: Number of folds.
        seed: Random seed.

    Returns:
        Training and validation row positions of every fold.
    """
    positions = np.arange(len({{ values }}))
    if strategy == "random":
{% if stratified %}
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
        return list(splitter.split(positions, {{ values }}))
{% else %}
        splitter = KFold(folds, shuffle=True, random_state=seed)
        return list(splitter.split(positions))
{% endif %}
    if split_values is None:
        raise ValueError(f"split values are required for the {strategy} strategy")
    if strategy == "group":
{% if stratified %}
        group_splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        return list(group_splitter.split(positions, {{ values }}, split_values))
{% else %}
        group_splitter = GroupKFold(folds, shuffle=True, random_state=seed)
        return list(group_splitter.split(positions, groups=split_values))
{% endif %}
    codes, _ = pd.factorize(_time_values(split_values), sort=True)
    moments = np.arange(codes.max() + 1)
    return [
        (positions[np.isin(codes, past)], positions[np.isin(codes, future)])
        for past, future in TimeSeriesSplit(folds).split(moments)
    ]


def check_no_leakage(train: pd.DataFrame, test: pd.DataFrame, brief: Brief) -> None:
    """Fail if rows, groups or future data are shared between two parts.

    Args:
        train: Rows used for fitting.
        test: Rows used for scoring.
        brief: Project brief.
    """
    if train.empty or test.empty:
        raise LeakageError("the training and evaluation parts must both have rows")
    shared = pd.MultiIndex.from_frame(train[brief.id_columns]).intersection(
        pd.MultiIndex.from_frame(test[brief.id_columns])
    )
    if len(shared):
        raise LeakageError(f"{len(shared)} row IDs appear in both training and evaluation data")
    column = brief.split.column
    if brief.split.strategy == "group" and column:
        groups = set(train[column]) & set(test[column])
        if groups:
            raise LeakageError(f"{len(groups)} groups appear in both training and evaluation data")
    if brief.split.strategy == "time" and column:
        times = _time_values(pd.concat([train[column], test[column]], ignore_index=True))
        if times.iloc[: len(train)].max() >= times.iloc[len(train) :].min():
            raise LeakageError("training data is not strictly older than evaluation data")
{% if cookiecutter.data_type != "tabular" %}
    if brief.group_column and set(train[brief.group_column]) & set(test[brief.group_column]):
        raise LeakageError(f"groups of {brief.group_column} are in both parts; use another split")
    if identical := set(train["content_sha256"]) & set(test["content_sha256"]):
        raise LeakageError(
            f"{len(identical)} samples have identical content in both training and evaluation "
            "data; reports/data_report.json lists the duplicates, and a person must decide"
        )


def warn_about_near_duplicates(train: pd.DataFrame, test: pd.DataFrame) -> int:
    """Warn if almost identical samples are in both parts. `samples.py` explains the method.

    Args:
        train: Training rows.
        test: Test rows.

    Returns:
        Number of test rows that look like a training row.
    """
    similar = int((samples.find_similar(test["fingerprint"], train["fingerprint"]) > 0).sum())
    if similar:
        logger.warning(
            "%d test samples are near-duplicates of training samples; add a group column that "
            "keeps them together, or the results may look too good",
            similar,
        )
    return similar
{% endif %}


def split_values(frame: pd.DataFrame, brief: Brief) -> pd.Series | None:
    """Get the group or time column.

    Args:
        frame: Data with the split column.
        brief: Project brief.

    Returns:
        The split column, or None for random splits.
    """
    return frame[brief.split.column] if brief.split.column else None


def split_frame(
    frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide the dataset into training and test data and check for leakage.

    Args:
        frame: Complete dataset.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Training data and test data.
    """
{% if task == "classification" %}
    target = frame[brief.target_column]
    check_class_sizes(target, target, config.cv_folds + 1, "the data")
{% endif %}
    train_rows, test_rows = holdout_indices(
        brief.split.strategy,
        {{ values_of_frame }},
        split_values(frame, brief),
        test_size=config.test_size,
        seed=config.split_seed,
    )
    train, test = frame.iloc[train_rows], frame.iloc[test_rows]
    check_no_leakage(train, test, brief)
{% if cookiecutter.data_type != "tabular" %}
    warn_about_near_duplicates(train, test)
{% endif %}
{% if task == "classification" %}
    check_class_sizes(train[brief.target_column], target, config.cv_folds, "the training data")
    check_class_sizes(test[brief.target_column], target, 1, "the test data")
{% elif task == "anomaly_detection" %}
    check_training_labels(train, brief)
{% endif %}
    return train, test


def fold_frames(
    frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
{% if cookiecutter.data_type == "tabular" %}
    """Divide training data into cross-validation folds and check each for leakage.
{% else %}
    """Divide training data for model selection, as set in the config, and check for leakage.
{% endif %}

    Args:
        frame: Training data.
        brief: Project brief.
        config: Evaluation settings.

    Yields:
        Training rows and validation rows of each fold.
    """
{% if cookiecutter.data_type == "tabular" %}
    folds = cv_indices(
        brief.split.strategy,
        {{ values_of_frame }},
        split_values(frame, brief),
        folds=config.cv_folds,
        seed=config.split_seed,
    )
{% else %}
    if config.model_selection == "validation_split":
        folds = [
            holdout_indices(
                brief.split.strategy,
                {{ values_of_frame }},
                split_values(frame, brief),
                test_size=config.validation_size,
                seed=config.split_seed,
            )
        ]
    else:
        folds = cv_indices(
            brief.split.strategy,
            {{ values_of_frame }},
            split_values(frame, brief),
            folds=config.cv_folds,
            seed=config.split_seed,
        )
{% endif %}
    for train_rows, validation_rows in folds:
        train, validation = frame.iloc[train_rows], frame.iloc[validation_rows]
        check_no_leakage(train, validation, brief)
        yield train, validation
