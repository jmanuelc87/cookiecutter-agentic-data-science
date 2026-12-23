def parse_times(values: pd.Series, brief: Brief) -> pd.Series:
    """Read times in the time zone of the brief.

    Args:
        values: Times as text or timestamps. Times without an offset are local times.
        brief: Project brief.

    Returns:
        Timestamps with a time zone.
    """
    name = brief.time_column
    try:
        times = pd.to_datetime(values)
    except ValueError:
        try:
            # Local times with a changing offset, for example because of daylight saving time.
            times = pd.to_datetime(values, utc=True)
        except ValueError:
            raise SchemaError(f"{name} has values that are not times") from None
    if not pd.api.types.is_datetime64_any_dtype(times) or times.isna().any():
        raise SchemaError(f"{name} has values that are not times")
    if times.dt.tz is not None:
        return times.dt.tz_convert(brief.time_zone)
    try:
        return times.dt.tz_localize(brief.time_zone)
    except ValueError:
        raise SchemaError(
            f"{name} has local times that do not exist or occur twice in {brief.time_zone}, "
            "because the clock changes. Store them with their UTC offset"
        ) from None


def is_future(frame: pd.DataFrame, brief: Brief) -> pd.Series:
    """Find the rows after the last known target value of all series.

    Args:
        frame: Raw data.
        brief: Project brief.

    Returns:
        True for each row that only has values known in advance.
    """
    times = parse_times(frame[brief.time_column], brief)
    return times > times[frame[brief.target_column].notna()].max()


def split_series(frame: pd.DataFrame, brief: Brief) -> list[pd.DataFrame]:
    """Divide the data into its series.

    Args:
        frame: Data with the series ID columns.
        brief: Project brief.

    Returns:
        The rows of each series.
    """
    if not brief.series_id_columns:
        return [frame]
    return [rows for _, rows in frame.groupby(brief.series_id_columns, sort=True)]


def _time_problems(frame: pd.DataFrame, brief: Brief, *, for_prediction: bool) -> list[str]:
    """Check that every series is complete. Gaps are reported here, never filled."""
    frame = frame.reset_index(drop=True)
    times = parse_times(frame[brief.time_column], brief)
    future = is_future(frame, brief)
    duplicates = irregular = missing = gaps = ended = unprepared = 0
    last = times[~future].max()
    for series in split_series(frame, brief):
        moments = pd.DatetimeIndex(times[series.index]).sort_values()
        duplicates += int(moments.duplicated().sum())
        moments = moments.unique()
        expected = pd.date_range(moments[0], moments[-1], freq=brief.frequency)
        irregular += len(moments.difference(expected))
        missing += len(expected.difference(moments))
        gaps += bool(len(expected.difference(moments)))
        ended += last not in moments
        if for_prediction and brief.known_in_advance:
            needed = pd.date_range(last, periods=brief.horizon + 1, freq=brief.frequency)[1:]
            unprepared += not needed.isin(moments).all()
    problems = []
    if duplicates:
        problems.append(f"{duplicates} duplicate timestamps")
    if irregular:
        problems.append(f"{irregular} timestamps do not fit the frequency {brief.frequency}")
    if missing:
        problems.append(
            f"{gaps} series have {missing} missing periods in total. Decide in read_raw what a "
            "missing period means, for example zero sales, and add the rows there"
        )
    if for_prediction and ended:
        problems.append(f"{ended} series end before the last period, so they cannot be forecast")
    if unprepared:
        problems.append(
            f"{unprepared} series lack rows for the next {brief.horizon} periods with the "
            f"columns known in advance: {brief.known_in_advance}"
        )
    return problems
