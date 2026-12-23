# AGENT:EXTEND data-schema
# Describe every raw column. Keep make_synthetic_data in line with this schema.
SCHEMA: dict[str, Column] = {
    "demo_customer_id": Column("text"),
    "region": Column("text", allowed=("north", "south", "east", "west")),
    "plan": Column("text", allowed=("basic", "plus", "premium")),
    "tenure_months": Column("number", minimum=0),
    "monthly_spend": Column("number", nullable=True, minimum=0),
    "support_tickets": Column("number", minimum=0),
    "demo_cancel_reason": Column("text", nullable=True),
    "demo_churned": Column("number", allowed=(0, 1)),
}


def make_synthetic_data(n_rows: int = DEMO_ROWS, seed: int = DEMO_SEED) -> pd.DataFrame:
    """Create a seeded synthetic dataset that matches `SCHEMA`.

    The tests always use this function, so they never need real data.

    Args:
        n_rows: Number of rows.
        seed: Random seed.

    Returns:
        Synthetic raw data.
    """
    rng = np.random.default_rng(seed)
    plan = rng.choice(["basic", "plus", "premium"], size=n_rows, p=[0.5, 0.3, 0.2])
    tenure = rng.integers(0, 72, size=n_rows)
    tickets = rng.poisson(1.5, size=n_rows)
    base_spend = pd.Series(plan).map({"basic": 20.0, "plus": 45.0, "premium": 80.0}).to_numpy()
    spend = np.round(np.clip(base_spend + rng.normal(0, 8, size=n_rows), 5, None), 2)
    signal = 0.9 * tickets - 0.05 * tenure - 0.02 * spend + 0.6
    churned = (rng.random(n_rows) < 1 / (1 + np.exp(-signal))).astype(int)
    reason = pd.Series(rng.choice(["price", "service"], size=n_rows)).where(churned == 1)
    return pd.DataFrame(
        {
            "demo_customer_id": [f"C{seed:03d}-{i:05d}" for i in range(n_rows)],
            "region": rng.choice(["north", "south", "east", "west"], size=n_rows),
            "plan": plan,
            "tenure_months": tenure,
            "monthly_spend": np.where(rng.random(n_rows) < 0.05, np.nan, spend),
            "support_tickets": tickets,
            "demo_cancel_reason": reason,
            "demo_churned": churned,
        }
    )
