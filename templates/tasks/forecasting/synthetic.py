# AGENT:EXTEND data-schema
# Describe every raw column. Keep make_synthetic_data in line with this schema.
SCHEMA: dict[str, Column] = {
    "demo_store": Column("text"),
    "demo_date": Column("text"),
    "promotion": Column("number", allowed=(0, 1)),
    "demo_units_returned": Column("number", nullable=True, minimum=0),
    "demo_units_sold": Column("number", minimum=0),
}

DEMO_PERIODS = 400


def make_synthetic_data(n_periods: int = DEMO_PERIODS, seed: int = DEMO_SEED) -> pd.DataFrame:
    """Create seeded synthetic series that match `SCHEMA`.

    Every series has its own level, trend and weekly pattern, higher sales during promotions, and
    noise. The tests always use this function, so they never need real data.

    Args:
        n_periods: Number of days in each series.
        seed: Random seed.

    Returns:
        Synthetic raw data, one row per store and day.
    """
    rng = np.random.default_rng(seed)
    days = np.arange(n_periods)
    dates = pd.date_range("2023-01-02", periods=n_periods).strftime("%Y-%m-%d")
    week = np.array([0.8, 0.85, 0.9, 1.0, 1.2, 1.35, 0.9])
    parts = []
    for store, level in (("S1", 80), ("S2", 150), ("S3", 240), ("S4", 60)):
        trend = 1 + rng.uniform(0.0002, 0.001) * days
        pattern = np.roll(week, rng.integers(0, 7))[days % 7]
        promotion = (rng.random(n_periods) < 0.12).astype(int)
        noise = rng.normal(1, 0.08, size=n_periods)
        units = np.round(np.clip(level * trend * pattern * (1 + 0.3 * promotion) * noise, 0, None))
        parts.append(
            pd.DataFrame(
                {
                    "demo_store": store,
                    "demo_date": dates,
                    "promotion": promotion,
                    "demo_units_returned": np.floor(units * rng.uniform(0, 0.05, size=n_periods)),
                    "demo_units_sold": units,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def make_scoring_data(brief: Brief) -> pd.DataFrame:
    """Create synthetic input for the predict step: recent history and the days to forecast.

    Args:
        brief: Project brief.

    Returns:
        Raw rows. The last `horizon` days of each series have no target, only the columns that
        are known in advance.
    """
    frame = make_synthetic_data(DEMO_PERIODS + brief.horizon)
    dates = sorted(frame[brief.time_column].unique())
    frame = frame[frame[brief.time_column] >= dates[-60 - brief.horizon]].reset_index(drop=True)
    future = frame[brief.time_column] >= dates[-brief.horizon]
    frame[brief.target_column] = frame[brief.target_column].mask(future)
    return frame.drop(columns=brief.unavailable_at_prediction)
