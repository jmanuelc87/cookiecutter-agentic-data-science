# AGENT:EXTEND data-schema
# Describe every raw column. Keep make_synthetic_data in line with this schema.
SCHEMA: dict[str, Column] = {
    "demo_payment_id": Column("text"),
    "channel": Column("text", allowed=("web", "app", "phone")),
    "amount": Column("number", minimum=0),
    "items": Column("number", minimum=1),
    "parcel_weight_kg": Column("number", minimum=0),
    "packing_minutes": Column("number", minimum=0),
    "hours_since_last_payment": Column("number", nullable=True, minimum=0),
    "demo_review_note": Column("text", nullable=True),
    "demo_is_anomaly": Column("number", allowed=(0, 1)),
}


def make_synthetic_data(n_rows: int = DEMO_ROWS, seed: int = DEMO_SEED) -> pd.DataFrame:
    """Create a seeded synthetic dataset that matches `SCHEMA`.

    Normal rows are either small private orders or large business orders. About 3% of the rows are
    injected anomalies: each of their values is common, but some fit a private order and others a
    business order. The tests always use this function, so they never need real data.

    Args:
        n_rows: Number of rows.
        seed: Random seed.

    Returns:
        Synthetic raw data.
    """
    rng = np.random.default_rng(seed)
    is_anomaly = (rng.permutation(n_rows) < round(0.03 * n_rows)).astype(int)
    is_business = rng.random(size=(n_rows, 1)) < 0.35
    # For anomalies, two of the four values come from each kind of order.
    mixed = rng.permuted(np.tile([True, True, False, False], (n_rows, 1)), axis=1)
    large = np.where(is_anomaly[:, None] == 1, mixed, is_business)
    size = np.exp(1.8 * large + rng.normal(0, 0.2, size=(n_rows, 4)))
    hours = 40 + 10 * rng.normal(size=n_rows)
    note = pd.Series(rng.choice(["checked", "called"], size=n_rows)).where(is_anomaly == 1)
    return pd.DataFrame(
        {
            "demo_payment_id": [f"P{seed:03d}-{i:05d}" for i in range(n_rows)],
            "channel": rng.choice(["web", "app", "phone"], size=n_rows, p=[0.5, 0.4, 0.1]),
            "amount": np.round(20 * size[:, 0], 2),
            "items": np.ceil(4 * size[:, 1]),
            "parcel_weight_kg": np.round(1.5 * size[:, 2], 2),
            "packing_minutes": np.round(3 * size[:, 3], 1),
            "hours_since_last_payment": np.where(
                rng.random(n_rows) < 0.05, np.nan, np.round(np.clip(hours, 0, None), 1)
            ),
            "demo_review_note": note,
            "demo_is_anomaly": is_anomaly,
        }
    )
