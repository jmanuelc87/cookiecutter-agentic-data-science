# AGENT:EXTEND data-schema
# Describe every raw column. Keep make_synthetic_data in line with this schema.
SCHEMA: dict[str, Column] = {
    "demo_customer_id": Column("text"),
    "visits_per_month": Column("number", minimum=0),
    "basket_value": Column("number", nullable=True, minimum=0),
    "discount_share": Column("number", minimum=0, maximum=1),
    "days_since_visit": Column("number", minimum=0),
    "channel": Column("text", allowed=("web", "app", "store")),
    "newsletter": Column("number", allowed=(0, 1)),
}


def synthetic_groups(n_rows: int, seed: int) -> np.ndarray:
    """Draw the hidden group of each synthetic row.

    The groups are not part of the data. Only tests compare them with the groups that were found.

    Args:
        n_rows: Number of rows.
        seed: Random seed.

    Returns:
        Numbers from 0 to 3, from the largest group to the smallest.
    """
    return np.random.default_rng(seed).choice(4, size=n_rows, p=[0.4, 0.27, 0.19, 0.14])


def make_synthetic_data(n_rows: int = DEMO_ROWS, seed: int = DEMO_SEED) -> pd.DataFrame:
    """Create a seeded synthetic dataset that matches `SCHEMA`.

    It has four kinds of customers. The tests always use this function, so they never need real
    data.

    Args:
        n_rows: Number of rows.
        seed: Random seed.

    Returns:
        Synthetic raw data.
    """
    group = synthetic_groups(n_rows, seed)
    rng = np.random.default_rng([seed, 1])

    def values(centers: list[float], spread: float) -> np.ndarray:
        return np.array(centers)[group] + rng.normal(0, spread, size=n_rows)

    app_share = np.array([0.2, 0.7, 0.2, 0.2])[group]
    is_app, is_web = rng.random(n_rows) < app_share, rng.random(n_rows) < 0.5
    basket = np.round(values([25, 30, 90, 35], 7).clip(1), 2)
    return pd.DataFrame(
        {
            "demo_customer_id": [f"C{seed:03d}-{i:05d}" for i in range(n_rows)],
            "visits_per_month": np.round(values([3, 12, 4, 2], 1).clip(0), 1),
            "basket_value": np.where(rng.random(n_rows) < 0.03, np.nan, basket),
            "discount_share": np.round(values([0.1, 0.15, 0.1, 0.6], 0.05).clip(0, 1), 3),
            "days_since_visit": np.round(values([12, 4, 10, 40], 4).clip(0)),
            "channel": np.where(is_app, "app", np.where(is_web, "web", "store")),
            "newsletter": rng.integers(0, 2, size=n_rows),
        }
    )
