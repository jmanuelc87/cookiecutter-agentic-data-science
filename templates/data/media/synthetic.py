# AGENT:EXTEND data-schema
# Describe every column of the manifest. Keep make_synthetic_data in line with this schema.
SCHEMA: dict[str, Column] = {
    ID: Column("text"),
    "{{ "text" if cookiecutter.data_type == "text" else "path" }}": Column("text"),
    "demo_group": Column("text"),
{% if cookiecutter.data_type == "text" %}
    "language": Column("text", allowed=("en", "es")),
{% elif cookiecutter.data_type == "image" %}
    "source": Column("text", allowed=("camera_1", "camera_2")),
{% else %}
    "source": Column("text", allowed=("microphone_1", "microphone_2")),
{% endif %}
{% if cookiecutter.task == "classification" %}
    "{{ cookiecutter.__demo_target }}": Column("number", allowed=(0, 1)),
{% elif cookiecutter.task == "regression" %}
    "{{ cookiecutter.__demo_target }}": Column("number", minimum=0),
{% elif cookiecutter.task == "anomaly_detection" %}
    "{{ cookiecutter.__demo_target }}": Column("number", allowed=(0, 1)),
{% endif %}
}


{% if cookiecutter.task == "clustering" %}
def synthetic_groups(n_rows: int, seed: int) -> np.ndarray:
    """Draw the hidden group of each synthetic sample.

    The groups are not part of the data. Only tests compare them with the groups that were found.

    Args:
        n_rows: Number of samples.
        seed: Random seed.

    Returns:
        Numbers from 0 to 3, from the largest group to the smallest.
    """
    return np.random.default_rng(seed).choice(4, size=n_rows, p=[0.4, 0.27, 0.19, 0.14])


{% endif %}
def synthetic_traits(n_rows: int, seed: int) -> list[samples.Traits]:
    """Draw what the synthetic samples show.

    Args:
        n_rows: Number of samples.
        seed: Random seed.

    Returns:
        One entry for each sample.
    """
    rng = np.random.default_rng(seed)
{% if cookiecutter.task == "classification" %}
    return [
        samples.Traits(position, label=bool(label), amount=float(amount))
        for position, (label, amount) in enumerate(
            zip(rng.random(n_rows) < 0.4, rng.random(n_rows), strict=True)
        )
    ]
{% elif cookiecutter.task == "regression" %}
    return [
        samples.Traits(position, amount=float(amount))
        for position, amount in enumerate(rng.random(n_rows))
    ]
{% elif cookiecutter.task == "anomaly_detection" %}
    unusual = rng.permutation(n_rows) < round(0.04 * n_rows)
    return [
        samples.Traits(position, amount=float(amount), unusual=bool(flag))
        for position, (amount, flag) in enumerate(zip(rng.random(n_rows), unusual, strict=True))
    ]
{% else %}
    return [
        samples.Traits(position, amount=float(amount), kind=int(kind))
        for position, (amount, kind) in enumerate(
            zip(rng.random(n_rows), synthetic_groups(n_rows, seed), strict=True)
        )
    ]
{% endif %}


def make_synthetic_data(n_rows: int = DEMO_ROWS, seed: int = DEMO_SEED) -> pd.DataFrame:
    """Create the manifest of a seeded synthetic dataset that matches `SCHEMA`.

    The tests always use this function, so they never need real data.
{% if cookiecutter.data_type != "text" %}
    `write_samples` creates the files.
{% endif %}

    Args:
        n_rows: Number of samples.
        seed: Random seed.

    Returns:
        Manifest rows.
    """
{% if cookiecutter.data_type != "text" or cookiecutter.task not in ["clustering"] %}
    rng = np.random.default_rng([seed, 1])
{% endif %}
{% if cookiecutter.data_type == "text" or cookiecutter.task in ["classification", "regression", "anomaly_detection"] %}
    traits = synthetic_traits(n_rows, seed)
{% endif %}
{% if cookiecutter.data_type == "text" %}
{% if cookiecutter.task == "clustering" %}
    # Two of the groups are in Spanish and two in English.
    languages = ["es" if kind < 2 else "en" for kind in synthetic_groups(n_rows, seed)]
{% else %}
    languages = [str(name) for name in rng.choice(["en", "es"], size=n_rows)]
{% endif %}
{% endif %}
    names = [f"S{seed:03d}-{i:05d}" for i in range(n_rows)]
    return pd.DataFrame(
        {
            ID: names,
{% if cookiecutter.data_type == "text" %}
            "text": [
                samples.make_sample(item, language, np.random.default_rng([seed, 2, item.position]))
                for item, language in zip(traits, languages, strict=True)
            ],
{% else %}
            "path": [f"{name}{samples.SUFFIX}" for name in names],
{% endif %}
            "demo_group": [f"G{seed:03d}-{i // DEMO_ROWS_PER_GROUP:04d}" for i in range(n_rows)],
{% if cookiecutter.data_type == "text" %}
            "language": languages,
{% elif cookiecutter.data_type == "image" %}
            "source": rng.choice(["camera_1", "camera_2"], size=n_rows),
{% else %}
            "source": rng.choice(["microphone_1", "microphone_2"], size=n_rows),
{% endif %}
{% if cookiecutter.task == "classification" %}
            "{{ cookiecutter.__demo_target }}": [int(bool(item.label)) for item in traits],
{% elif cookiecutter.task == "regression" %}
            "{{ cookiecutter.__demo_target }}": [samples.number_of(item) for item in traits],
{% elif cookiecutter.task == "anomaly_detection" %}
            "{{ cookiecutter.__demo_target }}": [int(item.unusual) for item in traits],
{% endif %}
        }
    )


def write_samples(frame: pd.DataFrame, manifest: Path, *, seed: int) -> None:
    """Write a synthetic manifest{% if cookiecutter.data_type != "text" %} and its files{% endif %}.

    Args:
        frame: Result of `make_synthetic_data`.
        manifest: File to write.{% if cookiecutter.data_type != "text" %} The samples go to the folder `files` next to it.{% endif %}

        seed: Seed that `frame` was created with.
    """
{% if cookiecutter.data_type == "text" %}
    manifest.parent.mkdir(parents=True, exist_ok=True)
{% else %}
    files = manifest.parent / FILES
    files.mkdir(parents=True, exist_ok=True)
    for name, item in zip(frame["path"], synthetic_traits(len(frame), seed), strict=True):
        content = samples.make_sample(item, np.random.default_rng([seed, 2, item.position]))
        (files / name).write_bytes(content)
{% endif %}
    frame.to_csv(manifest, index=False)
