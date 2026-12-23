def _column_problems(values: pd.Series, column: Column) -> list[str]:
    name = values.name
    present = values.dropna()
    problems = []
    if not column.nullable and len(present) < len(values):
        problems.append(f"{name} has {len(values) - len(present)} missing values")
    if column.kind == "number" and not present.empty:
        if not pd.api.types.is_numeric_dtype(present):
            return [*problems, f"{name} is not numeric"]
        if column.minimum is not None and (present < column.minimum).any():
            problems.append(f"{name} has values below {column.minimum}")
        if column.maximum is not None and (present > column.maximum).any():
            problems.append(f"{name} has values above {column.maximum}")
    if column.allowed is not None and not present.isin(column.allowed).all():
        problems.append(f"{name} has values outside the allowed set")
    return problems
