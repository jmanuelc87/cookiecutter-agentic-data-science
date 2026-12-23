def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Create the unfitted preprocessing for the given feature columns.

    Args:
        features: Training features, used only for column names and types.

    Returns:
        A transformer that must be fitted on training data only.
    """
    numeric = features.select_dtypes("number").columns.tolist()
    categorical = [name for name in features.columns if name not in numeric]
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median"{% if cookiecutter.task != "clustering" %}, add_indicator=True{% endif %})),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ]
    )
