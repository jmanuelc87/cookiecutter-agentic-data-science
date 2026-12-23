"""One feature pipeline, shared by training and prediction.

Every row is one forecast: a series, an origin, which is the last period whose value is known, and
a step into the future. All steps are predicted directly from what is known at the origin.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .brief import Brief, load_brief
from .config import Paths, load_evaluation_config, setup_logging
from .dataset import is_future, parse_times, split_series
from .evaluation import split_frame

logger = logging.getLogger(__name__)

# Number of past values that every forecast sees.
WINDOW = 14
# Columns that describe the forecast itself. They are not model inputs.
ROW_COLUMNS = ("origin", "level", "scale")


def history_needed(brief: Brief) -> int:
    """Count the known periods that a series needs before it can be forecast.

    Args:
        brief: Project brief.

    Returns:
        Number of periods.
    """
    return max(WINDOW, brief.seasonal_period or 1)


def build_features(frame: pd.DataFrame, brief: Brief) -> pd.DataFrame:
    """Create one row for every series, origin and step.

    Past values are divided by the recent level and spread of their series, so one model can learn
    from series of different sizes. Never use a value from after the origin here, except for
    columns in `known_in_advance`.

    Args:
        frame: Validated data. Rows after the last known target are the periods to forecast.
        brief: Project brief.

    Returns:
        Features and target. The target is missing if the predicted period is in the future.
    """
    frame = frame.assign(**{brief.time_column: parse_times(frame[brief.time_column], brief)})
    frame = frame.assign(_future=is_future(frame, brief)).sort_values(brief.time_column)
    series = split_series(frame, brief)
    needed = history_needed(brief)
    if short := sum((~rows["_future"]).sum() < needed for rows in series):
        raise ValueError(f"{short} series have too little history: {needed} periods are needed")
    return pd.concat([_series_rows(rows, brief) for rows in series], ignore_index=True)


def _series_rows(series: pd.DataFrame, brief: Brief) -> pd.DataFrame:
    """Create the rows of one series, sorted by origin and step."""
    known = series[~series["_future"]]
    values = known[brief.target_column].to_numpy(dtype=float)
    # Positions of the origin, the step and the predicted period, for every row.
    origins = np.arange(history_needed(brief) - 1, len(values))
    origin = np.repeat(origins, brief.horizon)
    step = np.tile(np.arange(1, brief.horizon + 1), len(origins))
    period = origin + step
    calendar = pd.date_range(
        known[brief.time_column].iloc[0],
        periods=len(values) + brief.horizon,
        freq=brief.frequency,
    )

    windows = np.lib.stride_tricks.sliding_window_view(values, WINDOW)[origin - WINDOW + 1]
    level = windows.mean(axis=1)
    scale = windows.std(axis=1)
    # A constant window has no spread; keep its values as they are.
    scale = np.where(scale > 0, scale, 1.0)

    def relative(past: np.ndarray) -> np.ndarray:
        return (past - level) / scale

    columns: dict[str, object] = {name: series[name].iloc[0] for name in brief.series_id_columns}
    columns |= {
        "origin": calendar[origin],
        brief.time_column: calendar[period],
        "step": step,
        "level": level,
        "scale": scale,
        **{f"lag_{i}": relative(windows[:, WINDOW - 1 - i]) for i in range(WINDOW)},
        "recent_mean": relative(windows[:, WINDOW // 2 :].mean(axis=1)),
        "window_minimum": relative(windows.min(axis=1)),
        "window_maximum": relative(windows.max(axis=1)),
        "day_of_week": calendar[period].day_of_week,
        "day_of_month": calendar[period].day,
        "month": calendar[period].month,
        "hour": calendar[period].hour,
    }
    if brief.seasonal_period:
        # The latest period at the same point of the season that is not after the origin.
        seasons_back = np.ceil(step / brief.seasonal_period).astype(int)
        columns["seasonal_lag"] = relative(values[period - brief.seasonal_period * seasons_back])
    # AGENT:EXTEND features
    # Add features that are known at the origin here. Index past values with `origin`.
    for name in series.columns.drop(["_future", brief.target_column, *brief.id_columns]):
        if name in brief.known_in_advance:
            future = series[name].reset_index(drop=True).reindex(period)
            columns[f"{name}_at_target"] = future.to_numpy()
        else:
            columns[f"{name}_at_origin"] = known[name].to_numpy()[origin]
    target = np.concatenate([values, np.full(brief.horizon, np.nan)])
    columns[brief.target_column] = target[period]
    return pd.DataFrame(columns)


def feature_columns(frame: pd.DataFrame, brief: Brief) -> list[str]:
    """List the model inputs, leaving out the target, IDs, times and scaling values.

    Args:
        frame: Data returned by `build_features`.
        brief: Project brief.

    Returns:
        Feature names in data order.
    """
    excluded = {*brief.non_feature_columns, *ROW_COLUMNS}
    return [name for name in frame.columns if name not in excluded]


{% include "data/tabular/preprocessor.py" %}


def run(paths: Paths) -> None:
    """Build features and write the training and test files.

    Args:
        paths: Project paths.
    """
    brief = load_brief(paths)
    rows = build_features(pd.read_csv(paths.dataset), brief).dropna(subset=brief.target_column)
    train, test = split_frame(rows, brief, load_evaluation_config(paths))
    paths.train.parent.mkdir(parents=True, exist_ok=True)
    test.to_csv(paths.test, index=False)
    train.to_csv(paths.train, index=False)
    logger.info("wrote %d training rows and %d test rows", len(train), len(test))


if __name__ == "__main__":
    setup_logging()
    run(Paths())
