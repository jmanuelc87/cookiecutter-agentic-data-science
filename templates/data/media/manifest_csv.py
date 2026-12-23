def _read_csv(path: Path) -> pd.DataFrame:
    try:
        names = pd.read_csv(path, nrows=0, encoding="utf-8").columns
        return pd.read_csv(
            path,
            dtype=dict.fromkeys(TEXT_COLUMNS, str),
            keep_default_na=False,
            na_values={name: list(MISSING) for name in names if name not in TEXT_COLUMNS},
            encoding="utf-8",
        )
    except UnicodeDecodeError as error:
        raise SchemaError(f"{path.name} is not UTF-8; convert it before you continue") from error
